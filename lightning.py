from types import SimpleNamespace
import torch

def read_conf_file(path):
    config = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()
                if value.lower() == "true":
                    value = True
                elif value.lower() == "false":
                    value = False
                elif value.lower() == "none":
                    value = None
                else:
                    try:
                        value = float(value) if '.' in value else int(value)
                    except ValueError:
                        pass
                config[key] = value
    return config

def merge_config(args, config_dict):
    for key, value in config_dict.items():
        setattr(args, key, value)
    return args


import sys
from args import train_argparser, eval_argparser

sys.argv = ['notebook', '--config', 'configs/ace2004.conf']

parser = train_argparser()
args = parser.parse_args()

# Load file .conf nếu có
if args.config:
    file_config = read_conf_file(args.config)
    for k, v in file_config.items():
        if not hasattr(args, k) or getattr(args, k) is None:
            setattr(args, k, v)
    args = merge_config(args, file_config)
# Convert sang SimpleNamespace để gọi config.xxx
args = SimpleNamespace(**vars(args))


from transformers import AutoTokenizer
from diffusionner.input_reader import JsonInputReader
import logging
from torch.utils.data import DataLoader
from diffusionner.entities import Dataset
from functools import partial
import random
from diffusionner import util


tokenizer = AutoTokenizer.from_pretrained(args.model_path)
logger = logging.getLogger()
input_reader = JsonInputReader(args.types_path, tokenizer, logger, repeat_gt_entities=args.repeat_gt_entities, pretrained_boundary=args.pretrained_boundary)
input_reader.read({'train': args.train_path, 'dev': args.valid_path})

train_dataset = input_reader.get_dataset('train')
dev_dataset = input_reader.get_dataset('dev')
dev_dataset.switch_mode(Dataset.EVAL_MODE)

def collate_fn_padding(batch, args):
    batch = list(filter(lambda x: x is not None, batch))
    padded_batch = dict()
    keys = batch[0].keys()
    number_cut_off_span = random.randint(0, len(batch[0]["gt_spans"])-1) if len(batch[0]["gt_spans"]) > 0 else 0
    for key in keys:
        samples = [s[key] for s in batch]
        if key.startswith("meta"):
            padded_batch[key] = samples
            continue

        if key.startswith("image_inputs"):
            if batch[0]["image_inputs"] == None:
                padded_batch["image_inputs"] = None
            else:
                padded_batch["image_inputs"] = dict((k , torch.cat([s["image_inputs"][k] for s in batch], dim=0) ) for k in batch[0]["image_inputs"].keys())
            continue
        
        if batch[0][key] is None:
            padded_batch[key] = None
            continue
        
        if (key == "gt_spans" or key == "gt_types" or key == "entity_masks") and args.dynamic_k:
            max_len = number_cut_off_span
            tensors = []
            for s in batch:
                data = s[key]
                if data.shape[0] >= max_len:
                    data = data[:max_len]
                else:
                    pad_len = max_len - data.shape[0]
                    pad = torch.zeros((pad_len,) + data.shape[1:], dtype=data.dtype, device=data.device)
                    data = torch.cat([data, pad], dim=0)
                tensors.append(data)
            padded_batch[key] = torch.stack(tensors)
            padded_batch["dynamic_k"] = torch.tensor(number_cut_off_span, dtype=torch.int)
            continue

        if not batch[0][key].shape:
            padded_batch[key] = torch.stack(samples)
        else:
            padded_batch[key] = util.padded_stack([s[key] for s in batch])

    return padded_batch

train_loader = DataLoader(
    train_dataset,
    batch_size=args.train_batch_size,
    shuffle=True,
    drop_last=False,
    num_workers=args.sampling_processes,
    collate_fn=partial(collate_fn_padding, args=args),
    persistent_workers=True,
    sampler=None
)
dev_loader = DataLoader(
    dev_dataset,
    batch_size=args.eval_batch_size,
    shuffle=False,
    drop_last=False,
    num_workers=args.sampling_processes,
    collate_fn=partial(collate_fn_padding, args=args),
    persistent_workers=True,
    sampler=None
)

for batch in train_loader:
    print(batch['encodings'].shape)
    break


import math
from typing import List, Tuple
from diffusionner import models
import pytorch_lightning as pl
import torch
from transformers import AutoConfig
from diffusionner.loss import Criterion
import os
from diffusionner.entities import Document, EntityType
from sklearn.metrics import precision_recall_fscore_support as prfs
from torch.optim.lr_scheduler import LambdaLR
from transformers import AdamW

def get_linear_schedule_with_warmup_two_stage(optimizer, num_warmup_steps_stage_one, num_training_steps_stage_one, num_warmup_steps_stage_two, num_training_steps_stage_two, stage_one_lr_scale, last_epoch=-1):
    def lr_lambda(current_step: int):
        if current_step < num_training_steps_stage_one:
            if current_step < num_warmup_steps_stage_one:
                return float(current_step) / float(max(1, num_warmup_steps_stage_one))
            progress = float(current_step - num_warmup_steps_stage_one) / float(max(1, num_training_steps_stage_one - num_warmup_steps_stage_one))
            return max(
                0.0, float(num_training_steps_stage_one - current_step) / float(max(1, num_training_steps_stage_one - num_warmup_steps_stage_one)) * stage_one_lr_scale
            )
        else:
            current_step = current_step - num_training_steps_stage_one
            if current_step < num_warmup_steps_stage_two:
                return float(current_step) / float(max(1, num_warmup_steps_stage_two))
            progress = float(current_step - num_warmup_steps_stage_two) / float(max(1, num_training_steps_stage_two - num_warmup_steps_stage_two))
            # return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(0.5) * 2.0 * progress)))
            return max(
                0.0, float(num_training_steps_stage_two - current_step) / float(max(1, num_training_steps_stage_two - num_warmup_steps_stage_two))
            )
    return LambdaLR(optimizer, lr_lambda, last_epoch)

class DiffusionNERTrainer(pl.LightningModule):
    def __init__(self, config, logger, train_sample_count):
        super().__init__()
        self.args = config

        model_class = models.get_model(self.args.model_type)
        model_config = AutoConfig.from_pretrained(self.args.model_path, cache_dir=self.args.cache_path)
        self.model = model_class.from_pretrained( self.args.model_path, ignore_mismatched_sizes=True, config = model_config, entity_type_count=input_reader.entity_type_count, lstm_layers = self.args.lstm_layers, span_attn_layers = self.args.span_attn_layers, timesteps = self.args.timesteps, beta_schedule = self.args.beta_schedule, sampling_timesteps = self.args.sampling_timesteps, num_proposals = self.args.num_proposals, scale = self.args.scale, extand_noise_spans = self.args.extand_noise_spans, span_renewal = self.args.span_renewal, step_ensemble = self.args.step_ensemble, prop_drop = self.args.prop_drop, soi_pooling = self.args.soi_pooling, pos_type =  self.args.pos_type, step_embed_type = self.args.step_embed_type, sample_dist_type = self.args.sample_dist_type, split_epoch = self.args.split_epoch, pool_type = self.args.pool_type, wo_self_attn = self.args.wo_self_attn, wo_cross_attn = self.args.wo_cross_attn)
        
        self.custom_logger = logger

        self.weight_dict = {'loss_ce': args.loss_class_weight, 'loss_boundary': args.loss_boundary_weight}
        losses = ['labels', 'boundary']
        self.criterion = Criterion(input_reader.entity_type_count, self.weight_dict, args.nil_weight, losses, args.type_loss, args.match_class_weight, args.match_boundary_weight, args.match_boundary_type, args.match_solver)
        self._predictions_path = os.path.join(args.log_path, 'predictions_%s_epoch_%s.json')
        self._examples_path = os.path.join(args.log_path, 'examples_%s_%s_epoch_%s.html')

        self._pseudo_entity_type = EntityType('Entity', 1, 'Entity', 'Entity')
        self._train_sample_count = train_sample_count
        self._world_size = 1

        self._gt_entities = [] 
        self._pred_entities = []
        self._raw_preds = []
        self._raw_raw_preds = []
        self._convert_gt(dev_dataset.documents)  

    def _convert_gt(self, docs: List[Document]):
        for doc in docs:
            gt_entities = doc.entities
            sample_gt_entities = [entity.as_tuple_token() for entity in gt_entities]
            self._gt_entities.append(sample_gt_entities)

    def _convert_pred_entities(self, pred_types: torch.tensor, pred_spans: torch.tensor, pred_scores: torch.tensor,  left_scores, right_scores, type_scores, doc):
        converted_preds = []
        
        decode_entity = dict(tokens=[t.phrase for t in doc.tokens], entities=[], org_id= doc.doc_id)
        for i in range(pred_types.shape[0]):
            label_idx = pred_types[i].item()
            entity_type = input_reader.get_entity_type(label_idx)

            start, end = pred_spans[i].tolist()
            entity_score = pred_scores[i].item()
            cls_score = type_scores[i].item()
            left_score = left_scores[i].item()
            right_score = right_scores[i].item()

            converted_pred = (start, end, entity_type, entity_score)
            converted_preds.append(converted_pred)
            decode_entity["entities"].append({"start": start, "end": end, "entity_type":entity_type.identifier, "cls_score": round(cls_score, 2), "left_score": round(left_score, 2), "right_score": round(right_score, 2), "entity_score": round(entity_score, 2)})
        self._raw_preds.append(decode_entity)
        return converted_preds
    
    def _remove_duplicate(self, entities):
        non_duplicate_entities = []
        for i, can_entity in enumerate(entities):
            find = False
            for j, entity in enumerate(non_duplicate_entities):
                if can_entity[0] == entity[0] and can_entity[1] == entity[1]:
                    find = True
            if not find:
                non_duplicate_entities.append(can_entity)
        return non_duplicate_entities

    def _remove_overlapping(self, entities):
        non_overlapping_entities = []
        for i, entity in enumerate(entities):
            if not self._is_overlapping(entity, non_overlapping_entities):
                non_overlapping_entities.append(entity)

        return non_overlapping_entities

    def _remove_partial_overlapping(self, entities):
        non_overlapping_entities = []
        for i, entity in enumerate(entities):
            if not self._is_partial_overlapping(entity, non_overlapping_entities):
                non_overlapping_entities.append(entity)

        return non_overlapping_entities

    def _is_partial_overlapping(self, e1, entities):
        for e2 in entities:
            if self._check_partial_overlap(e1, e2):
                return True

        return False

    def _is_overlapping(self, e1, entities):
        for e2 in entities:
            if self._check_overlap(e1, e2):
                return True

        return False

    def _check_overlap(self, e1, e2):
        if e1[1] < e2[0] or e2[1] < e1[0]:
            return False
        else:
            return True
    
    def _check_partial_overlap(self, e1, e2):
        if (e1[0] < e2[0] and e2[0]<=e1[1] and e1[1]<e2[1] ) or  (e2[0]<e1[0] and e1[0] <= e2[1] and e2[1] < e1[1]):
            return True
        else:
            return False
        
    def _log(self, text):
        print(text)
        
    def _convert_by_setting(self, gt: List[List[Tuple]], pred: List[List[Tuple]],
                            include_entity_types: bool = True, include_score: bool = False):
        assert len(gt) == len(pred)

        # either include or remove entity types based on setting
        def convert(t):
            if not include_entity_types:
                # remove entity type and score for evaluation
                c = [t[0], t[1], self._pseudo_entity_type]
            else:
                c = list(t[:3])

            if include_score and len(t) > 3:
                # include prediction scores
                c.append(t[3])

            return tuple(c)

        converted_gt, converted_pred = [], []

        for sample_gt, sample_pred in zip(gt, pred):
            converted_gt.append([convert(t) for t in sample_gt])
            converted_pred.append([convert(t) for t in sample_pred])

        return converted_gt, converted_pred

    def _score(self, gt: List[List[Tuple]], pred: List[List[Tuple]], print_results: bool = False, cls_metric = False):
        assert len(gt) == len(pred)
        # import pdb;pdb.set_trace()

        gt_flat = []
        pred_flat = []
        types = set()

        for (sample_gt, sample_pred) in zip(gt, pred):
            union = set()
            if cls_metric:
                union.update(sample_gt)
                loc_gt = list(map(lambda x:(x[0],x[1]), sample_gt))
                sample_loc_true_pred =  list(filter(lambda x:(x[0], x[1]) in  loc_gt, sample_pred))
                union.update(sample_loc_true_pred)
            else:
                union.update(sample_gt)
                union.update(sample_pred)

            for s in union:
                if s in sample_gt:
                    t = s[2]
                    gt_flat.append(t.index)
                    types.add(t)
                else:
                    gt_flat.append(-1)

                if s in sample_pred:
                    t = s[2]
                    pred_flat.append(t.index)
                    types.add(t)
                else:
                    pred_flat.append(-1)
        metrics = self._compute_metrics(gt_flat, pred_flat, types, print_results)
        return metrics
    
    def _compute_metrics(self, gt_all, pred_all, types, print_results: bool = False):
        labels = [t.index for t in types]
        per_type = prfs(gt_all, pred_all, labels=labels, average=None)
        micro = prfs(gt_all, pred_all, labels=labels, average='micro')[:-1]
        macro = prfs(gt_all, pred_all, labels=labels, average='macro')[:-1]
        total_support = sum(per_type[-1])

        if print_results:
            self._print_results(per_type, list(micro) + [total_support], list(macro) + [total_support], types)

        return [m * 100 for m in micro + macro]

    def _print_results(self, per_type: List, micro: List, macro: List, types: List):
        columns = ('type', 'precision', 'recall', 'f1-score', 'support')

        row_fmt = "%20s" + (" %12s" * (len(columns) - 1))
        self._log(row_fmt % columns)

        metrics_per_type = []
        for i, t in enumerate(types):
            metrics = []
            for j in range(len(per_type)):
                metrics.append(per_type[j][i])
            metrics_per_type.append(metrics)

        for m, t in zip(metrics_per_type, types):
            self._log(row_fmt % self._get_row(m, t.short_name))

        self._log('')

        # micro
        self._log(row_fmt % self._get_row(micro, 'micro'))

        # macro
        self._log(row_fmt % self._get_row(macro, 'macro'))

    def _get_row(self, data, label):
        row = [label]
        for i in range(len(data) - 1):
            row.append("%.2f" % (data[i] * 100))
        row.append(data[3])
        return tuple(row)

    def _get_optimizer_params(self, model):
        param_optimizer = list(model.named_parameters())
        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        # regressier
        optimizer_params = [
            {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
             'weight_decay': self.args.weight_decay},
            {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}]

        return optimizer_params        

    def eval_batch(self, outputs, batch = None):
        entity_logits = outputs["pred_logits"]
        pred_left = outputs["pred_left"]
        pred_right = outputs["pred_right"]

        batch_size = entity_logits.shape[0] 
        entity_left = pred_left.argmax(dim=-1)
        entity_right = pred_right.argmax(dim=-1)
        batch_entity_left_scores = pred_left.max(dim=-1)[0]
        batch_entity_right_scores = pred_right.max(dim=-1)[0]

        entity_prob = entity_logits.softmax(-1)
        batch_entity_types = entity_prob.argmax(dim=-1)

        batch_entity_scores = entity_prob.max(dim=-1)[0]
        batch_entity_mask = (batch_entity_scores > self.args.cls_threshold) * (batch_entity_types != 0)

        batch_entity_spans = torch.stack([entity_left, entity_right], dim=-1)
        # batch_entity_mask = batch_entity_mask * (batch_entity_spans[:,:,0] <= batch_entity_spans[:,:,1])
        batch_entity_mask = batch_entity_mask * (batch_entity_spans[:,:,0] <= batch_entity_spans[:,:,1]) * ((batch_entity_left_scores > self.args.boundary_threshold) | (batch_entity_right_scores > self.args.boundary_threshold))

        batch_entity_mask = batch_entity_mask * ((batch_entity_left_scores + batch_entity_right_scores + batch_entity_scores) > self.args.entity_threshold)

        def roundlist(x):
            return list(map(lambda x:round(x, 2), x))

        for i in range(batch_size):
            
            doc = batch["meta_doc"][i]
            if input_reader.entity_type_count < 1000 and self.args.store_predictions:
                decode_entity = dict(tokens=[t.phrase for t in doc.tokens], pre_entities=[], gt_entities = [], org_id= doc.doc_id)

                gt_converted_entities = []
                for entity in doc.entities:
                    entity = entity.as_tuple_token()
                    entity_span = entity[:2]
                    span_tokens = util.get_span_tokens(doc.tokens, entity_span)
                    entity_type = entity[2].identifier
                    entity_phrase = str(span_tokens)
                    converted_entity = dict(type=entity_type, start=span_tokens[0].index, end=span_tokens[-1].index, phrase=entity_phrase)
                    gt_converted_entities.append(converted_entity)
                decode_entity["gt_entities"] = sorted(gt_converted_entities, key=lambda e: e['start'])

            
                for j in range(entity_left.size(1)):
                    span_tokens = str(util.get_span_tokens(doc.tokens, batch_entity_spans[i][j]))
                    decode_entity["pre_entities"].append(dict(entity_left=entity_left[i][j].item(), entity_right=entity_right[i][j].item(), phrase=span_tokens, entity_type=input_reader.get_entity_type(batch_entity_types[i][j].item()).identifier, entity_prob = roundlist(entity_prob[i][j].tolist())))
                self._raw_raw_preds.append(decode_entity)

            # #query
            entity_mask = batch_entity_mask[i]

            # #query
            entity_types = batch_entity_types[i]
            entity_spans = batch_entity_spans[i]
            entity_scores = batch_entity_scores[i]

            # #ent
            valid_entity_types = entity_types[entity_mask]
            valid_entity_spans = entity_spans[entity_mask]
            valid_type_scores = entity_scores[entity_mask]

            valid_left_scores = batch_entity_left_scores[i][entity_mask]
            valid_right_scores = batch_entity_right_scores[i][entity_mask]
            valid_entity_scores = valid_type_scores + valid_left_scores + valid_right_scores


            sample_pred_entities = self._convert_pred_entities(valid_entity_types, valid_entity_spans, valid_entity_scores, valid_left_scores, valid_right_scores, valid_type_scores, doc)
            sample_pred_entities = sorted(sample_pred_entities, key=lambda x:x[3], reverse=True)

            if self.args.no_overlapping:
                sample_pred_entities = self._remove_overlapping(sample_pred_entities)
            elif self.args.no_partial_overlapping:
                sample_pred_entities = self._remove_partial_overlapping(sample_pred_entities)
            if self.args.no_duplicate:
                sample_pred_entities = self._remove_duplicate(sample_pred_entities)

            self._pred_entities.append(sample_pred_entities)

    def compute(self, output, gt_types, gt_spans, entity_masks, epoch, batch = None):

        gt_types_wo_nil = gt_types.masked_select(entity_masks)
        
        if len(gt_types_wo_nil) == 0:
            None

        sizes = [i.sum() for i in entity_masks]
        entity_masks = entity_masks.unsqueeze(2).repeat(1, 1, 2)
        spans_wo_nil = gt_spans.masked_select(entity_masks).view(-1, 2)

        targets = {"labels": gt_types_wo_nil, "gt_left":spans_wo_nil[:, 0], "gt_right":spans_wo_nil[:, 1], "sizes":sizes}

        train_loss = []
        indices = None

        pred_logits, pred_left, pred_right, pred_left, pred_right = output["pred_logits"], output["pred_spans"][:, :, 0], output["pred_spans"][:, :, 1], output["pred_left"], output["pred_right"]

        outputs = {"pred_logits":pred_logits, "pred_left":pred_left, "pred_right":pred_right, "token_mask": batch["token_masks"]}
        loss_dict, indices = self.criterion(outputs, targets, epoch, indices = indices)
        
        train_loss = sum(loss_dict[k] * self.weight_dict[k] for k in loss_dict.keys())
        
        return train_loss
    
    def compute_scores(self):
        self._log("Evaluation")

        self._log("")
        self._log("--- NER ---")
        self._log("")
        gt, pred = self._convert_by_setting(self._gt_entities, self._pred_entities, include_entity_types=True)
        ner_eval = self._score(gt, pred, print_results=True)

        self._log("")
        self._log("--- NER on Localization ---")
        self._log("")
        gt_wo_type, pred_wo_type = self._convert_by_setting(self._gt_entities, self._pred_entities, include_entity_types=False)
        ner_loc_eval = self._score(gt_wo_type, pred_wo_type, print_results=True)


        self._log("")
        self._log("--- NER on Classification ---")
        self._log("")
        ner_cls_eval = self._score(gt, pred, print_results=True, cls_metric= True)

        return ner_eval, ner_loc_eval, ner_cls_eval


    def forward(self, batch, is_train = True):
        if is_train:
            output = self.model(
                encodings=batch['encodings'], 
                context_masks=batch['context_masks'], 
                seg_encoding = batch['seg_encoding'], 
                context2token_masks = batch['context2token_masks'], 
                token_masks = batch['token_masks'],
                entity_spans = batch['gt_spans'],
                entity_types = batch['gt_types'],
                entity_masks = batch['entity_masks'],
                meta_doc = batch['meta_doc'], 
                epoch = self.current_epoch)
        else:
            output = self.model(
                encodings=batch['encodings'], 
                context_masks=batch['context_masks'], 
                seg_encoding = batch['seg_encoding'], 
                context2token_masks = batch['context2token_masks'], 
                token_masks = batch['token_masks'],
                meta_doc = batch['meta_doc'])
        return output
        
    def training_step(self, batch, batch_idx):        
        output = self(batch, is_train = True)
        gt_types = batch["gt_types"]
        gt_spans = batch["gt_spans"]
        entity_masks = batch["entity_masks"]
        epoch = self.current_epoch
        train_loss = self.compute(output, gt_types, gt_spans, entity_masks, epoch, batch)
        self.log("train_loss", train_loss, batch_size = self.args.train_batch_size) if train_loss is not None else self.log("train_loss", 0.1, batch_size = self.args.train_batch_size)
        return train_loss
    
    def validation_step(self, batch, batch_idx):
        output = self(batch, is_train = True)
        # gt_types = batch["gt_types"]
        # gt_spans = batch["gt_spans"]
        # entity_masks = batch["entity_masks"]
        # epoch = self.current_epoch
        # val_loss = self.compute(output, gt_types, gt_spans, entity_masks, epoch, batch)
        # self.log("val_loss", val_loss, batch_size = self.args.eval_batch_size) if val_loss is not None else self.log("val_loss", 0.1, batch_size = self.args.eval_batch_size)

        self.eval_batch(output, batch)
        
        return None

    def on_validation_epoch_start(self):
        self._pred_entities = []
        self._raw_preds = []
        self._raw_raw_preds = []

    def on_validation_epoch_end(self):
        ner_eval, ner_loc_eval, ner_cls_eval = self.compute_scores()
        # only log micro f1
        self.log("ner_eval", ner_eval[2], batch_size = self.args.eval_batch_size)
    
    def configure_optimizers(self):
        args = self.args
        optimizer = AdamW(
            self._get_optimizer_params(self.model),
            lr=float(args.lr),
            weight_decay=args.weight_decay,
            correct_bias=False
        )
        
        # get warmup steps
        updates_epoch = math.ceil(self._train_sample_count / (args.train_batch_size * self._world_size))
        updates_total_stage_one = updates_epoch * args.split_epoch
        updates_total_stage_two = updates_epoch * (args.epochs - args.split_epoch)

        scheduler = get_linear_schedule_with_warmup_two_stage(optimizer,
            num_warmup_steps_stage_one = args.lr_warmup * updates_total_stage_one,
            num_training_steps_stage_one = updates_total_stage_one,
            num_warmup_steps_stage_two = args.lr_warmup * updates_total_stage_two,
            num_training_steps_stage_two = updates_total_stage_two,
            stage_one_lr_scale = args.stage_one_lr_scale)

        return [optimizer], [scheduler]
    
# test model
test_model = DiffusionNERTrainer(args, logger, train_dataset.document_count)
test_model.eval()
out = test_model(batch)
print(out.keys())


from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint

model = DiffusionNERTrainer(args, logger, train_dataset.document_count)
model.train()  
tslogger = CSVLogger(args.log_path, name='ace2004_train')
checkpoint_callback = ModelCheckpoint(
    monitor='ner_eval',
    dirpath=os.path.join(args.log_path, 'checkpoints'),
    filename='ace04-{epoch:02d}-{ner_eval:.2f}',
    save_top_k=1,
    mode='max',
)
trainer = pl.Trainer(
    max_epochs=args.epochs,
    logger=tslogger,
    callbacks=[checkpoint_callback],
    log_every_n_steps=1,
    num_sanity_val_steps=0,
    gradient_clip_val=args.max_grad_norm,
)
trainer.fit(model, train_loader, dev_loader)