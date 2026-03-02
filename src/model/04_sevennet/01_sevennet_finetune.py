"""
SevenNet Fine-tuning Script
"""

import os
import argparse
from copy import deepcopy
import torch
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset

import sevenn.util as util
from sevenn.nn.scale import SpeciesWiseRescale
from sevenn.train.graph_dataset import SevenNetGraphDataset
from sevenn.train.trainer import Trainer
from sevenn.error_recorder import ErrorRecorder
from sevenn.sevenn_logger import Logger


def main():
    parser = argparse.ArgumentParser(description='Fine-tune SevenNet model')
    parser.add_argument('--data_files', type=str, nargs='+', required=True,
                       help='Data files (extxyz, OUTCAR, etc.)')
    parser.add_argument('--work_dir', type=str, default='./sevennet_finetune',
                       help='Working directory')
    parser.add_argument('--pretrained', type=str, default='SevenNet-Omni',
                       help='Pretrained model name (e.g., SevenNet-Omni) or checkpoint path')
    parser.add_argument('--modal', type=str, default='mpa',
                       help='Task/modal name for multi-task pretrained models (e.g., mpa, matpes_r2scan)')
    parser.add_argument('--train_ratio', type=float, default=0.9,
                       help='Training data ratio')
    parser.add_argument('--valid_size', type=int, default=50,
                       help='Validation set size')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--epochs', type=int, default=150)
    
    args = parser.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    
    # Load model
    print(f"Loading model: {args.pretrained}")

    alias_map = {
        'omni': 'SevenNet-Omni',
        'sevennet-omni': 'SevenNet-Omni',
        '7net-omni': 'SevenNet-Omni',
        '7net-0': '7net-0',
    }
    key = args.pretrained.strip()

    if os.path.isfile(key):
        cp_path = key
        print(f"Using checkpoint path: {cp_path}")
    else:
        model_name = alias_map.get(key.lower(), key)
        cp_path = util.pretrained_name_to_path(model_name)
        print(f"Resolved pretrained name '{model_name}' -> {cp_path}")
    
    model, config = util.model_from_checkpoint(cp_path)
    if args.modal:
        config['modal'] = args.modal
        print(f"Using modal/task: {args.modal}")
    
    # Make shift/scale trainable for faster convergence
    shift_scale = model._modules['rescale_atomic_energy']
    shift = shift_scale.shift.tolist()
    scale = shift_scale.scale.tolist()
    model._modules['rescale_atomic_energy'] = SpeciesWiseRescale(
        shift=shift, scale=scale, train_shift_scale=True
    )
    
    # Prepare dataset
    print(f"\nBuilding dataset from {len(args.data_files)} files...")
    dataset = SevenNetGraphDataset(
        cutoff=config['cutoff'],
        root=args.work_dir,
        files=args.data_files,
        processed_name='train.pt'
    )
    
    print(f"Total: {len(dataset)} structures")
    print(f"Atoms: {dataset.natoms}")
    
    # Split dataset
    num_train = int(len(dataset) * args.train_ratio)
    train_indices = list(range(num_train))
    valid_indices = list(range(num_train, num_train + args.valid_size))
    
    dataset = dataset.shuffle()
    train_dataset = Subset(dataset, train_indices)
    valid_dataset = Subset(dataset, valid_indices)
    
    print(f"Train: {len(train_dataset)}, Valid: {len(valid_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size)
    
    # Setup trainer
    # Calculate scheduler iters based on epochs for smooth decay
    scheduler_iters = max(args.epochs // 2, 10)
    config.update({
        'optimizer': 'adam',
        'optim_param': {'lr': args.lr},
        'scheduler': 'linearlr',
        'scheduler_param': {'start_factor': 1.0, 'total_iters': scheduler_iters, 'end_factor': 0.01},
        'is_ddp': False,
    })
    
    trainer = Trainer.from_config(model, config)
    train_recorder = ErrorRecorder.from_config(config)
    valid_recorder = deepcopy(train_recorder)
    
    # Training loop
    logger = Logger()
    logger.screen = True
    
    with logger:
        logger.greeting()
        
        for epoch in range(1, args.epochs + 1):
            logger.timer_start('epoch')
            logger.writeline(f'Epoch {epoch}/{args.epochs}  LR: {trainer.get_lr():.6f}')
            
            trainer.run_one_epoch(train_loader, is_train=True, error_recorder=train_recorder)
            trainer.run_one_epoch(valid_loader, is_train=False, error_recorder=valid_recorder)
            trainer.scheduler_step()
            
            train_err = train_recorder.epoch_forward()
            valid_err = valid_recorder.epoch_forward()
            
            logger.bar()
            logger.write_full_table([train_err, valid_err], ['Train', 'Valid'])
            logger.timer_end('epoch', message=f'Epoch {epoch} elapsed')
    
    # Save checkpoint
    checkpoint = os.path.join(args.work_dir, 'checkpoint_fine_tuned.pth')
    trainer.write_checkpoint(checkpoint, config=config, epoch=args.epochs)
    print(f"\nCheckpoint saved: {checkpoint}")


if __name__ == '__main__':
    main()
