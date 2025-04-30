import numpy as np
import argparse
from pathlib import Path
import torch
import json
import os
from chgnet.model import CHGNet
from chgnet.trainer import Trainer
from chgnet.data.dataset import StructureData, get_train_val_test_loader
from pymatgen.core import Structure

# Import logging utilities
from utils import setup_logging

def parse_args():
    parser = argparse.ArgumentParser(description='CHGNet Fine-tuning Script')
    parser.add_argument('--json-path', type=str, required=True,
                        help='Path to training data JSON file')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Training batch size')
    parser.add_argument('--train-ratio', type=float, default=0.9,
                        help='Training set ratio')
    parser.add_argument('--val-ratio', type=float, default=0.05,
                        help='Validation set ratio')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum training epochs')
    parser.add_argument('--learning-rate', type=float, default=1e-3,
                        help='Initial learning rate')
    parser.add_argument('--weight-decay', type=float, default=0,
                        help='Optimizer weight decay (L2 regularization)')
    parser.add_argument('--early-stop-patience', type=int, default=0,
                        help='Early stopping patience (stop after N epochs without improvement)')
    parser.add_argument('--early-stop-delta', type=float, default=0.0,
                        help='Early stopping minimum improvement threshold')
    parser.add_argument('--output-dir', type=str, default='./results',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cpu', 'cuda'],
                        help='Computation device')
    parser.add_argument('--train-atomref', action='store_true',
                        help='Whether to train atomic reference energies')
    parser.add_argument('--targets', type=str, default='ef',
                        choices=['e', 'ef', 'efs', 'efsm'],
                        help='Training targets: e=energy, f=forces, s=stress, m=magnetic moments')
    return parser.parse_args()


def load_dataset(json_path, logger):
    """Load dataset, return data dictionary"""
    logger.info(f"Loading dataset: {json_path}")
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # evaluate the dataset
    n = len(data['structures'])
    logger.info(f"Successfully loaded {n} structures")
    return data


def freeze_layers(model, logger):
    """Freeze part of the model, keeping only the last atom convolution layer trainable"""
    logger.info("Freezing model layers except the last atom convolution layer")
    for layer in [
        model.atom_embedding,
        model.bond_embedding,
        model.angle_embedding,
        model.bond_basis_expansion,
        model.angle_basis_expansion,
        model.atom_conv_layers[:-1],  # Freeze all atom conv layers except the last one
        model.bond_conv_layers,
        model.angle_layers,
    ]:
        for param in layer.parameters():
            param.requires_grad = False
 
    return model


def save_predictions(dft_e, nnp_e, dft_f, nnp_f, output_dir, logger):
    """Save predictions for later plotting"""
    # Create predictions directory
    pred_dir = Path(output_dir) / 'predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)
    
    # Save arrays
    np.save(pred_dir / 'dft_energies.npy', dft_e)
    np.save(pred_dir / 'nnp_energies.npy', nnp_e)
    
    # Ensure data is saved in a format that can be correctly loaded
    dft_f_array = np.array(dft_f, dtype=object)
    nnp_f_array = np.array(nnp_f, dtype=object)
    
    np.save(pred_dir / 'dft_forces.npy', dft_f_array)
    np.save(pred_dir / 'nnp_forces.npy', nnp_f_array)
    
    logger.info(f"Successfully saved prediction arrays to {pred_dir}")


def predict_structure(model, struct):
    """Predict structure properties"""
    return model.predict_structure(struct)


def main():
    args = parse_args()
    
    # Prepare output directory structure
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set up logging
    logger = setup_logging(output_dir, 'finetune')
    logger.info(f"Configuration: {args}")
    
    # Set computation device
    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    logger.info(f"Using device: {device}")

    # Load and construct structure list
    data = load_dataset(args.json_path, logger)
    structures = []
    for s in data['structures']:
        structures.append(
            Structure(s['lattice'], s['species'], s['coords'], coords_are_cartesian=False)
        )

    # Load dataset and DataLoader
    dataset = StructureData(
        structures=structures,
        energies=data['labels']['energies'],
        forces=data['labels']['forces'],
        stresses=data['labels'].get('stresses'),
        magmoms=data['labels'].get('magmoms')
    )
    train_loader, val_loader, test_loader = get_train_val_test_loader(
        dataset,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        pin_memory=(args.device == 'cuda')
    )
    logger.info("Data loading complete, starting training process")

    # Initialize model and Trainer
    model = CHGNet.load()
    model = freeze_layers(model, logger)
    model.to(device)
    trainer = Trainer(
        model=model,
        targets=args.targets,
        optimizer='Adam',
        scheduler='CosLR',
        criterion='MSE',
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        use_device=args.device,
        print_freq=1
    )

    # Execute training
    logger.info("Starting model training...")
    trainer.train(
        train_loader,
        val_loader,
        test_loader,
        train_composition_model=args.train_atomref
    )

    # Create checkpoint directory
    ckpt_dir = output_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    # Load best model for evaluation and save prediction data
    best_model_path = ckpt_dir / 'best_model.pth'
    if best_model_path.exists():
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        logger.info(f"Loaded best model: {best_model_path}")
    else:
        logger.warning("Best model not found, using current weights for prediction")
    model.eval()

    # Collect prediction data
    logger.info("Starting model prediction data generation...")
    dft_e = np.array(data['labels']['energies'])
    dft_f = data['labels']['forces']
    nnp_e, nnp_f = [], []
    
    for i, struct in enumerate(structures):
        pred = predict_structure(model, struct)
        nnp_e.append(pred['e'])
        nnp_f.append(pred['f'])
        if (i+1) % 100 == 0:
            logger.info(f"Completed prediction for {i+1}/{len(structures)} structures")
    
    nnp_e = np.array(nnp_e)
    logger.info("Prediction data generation complete")

    # Save prediction arrays for later plotting
    save_predictions(dft_e, nnp_e, dft_f, nnp_f, output_dir, logger)

    # Save final model weights
    torch.save(model.state_dict(), ckpt_dir / 'final_model.pth')
    logger.info("Training and evaluation complete, model weights and prediction data saved")


if __name__ == '__main__':
    main()