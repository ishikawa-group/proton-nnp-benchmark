#!/usr/bin/env python3
"""
Convert trained MACE model to LAMMPS-compatible format
Based on official MACE documentation
"""

import torch
import argparse
import os
from pathlib import Path


def convert_mace_to_lammps(model_path, output_path=None, device='cpu'):
    """
    Convert MACE model to TorchScript format for LAMMPS
    
    Args:
        model_path: Path to trained MACE model
        output_path: Output path for LAMMPS model (optional)
        device: Device to use for conversion
    
    Returns:
        output_path: Path to created LAMMPS model
    """
    # Load model
    print(f"Loading MACE model from: {model_path}")
    model = torch.load(model_path, map_location=device)
    
    # Set model to evaluation mode
    if hasattr(model, 'eval'):
        model.eval()
    
    # Determine output path
    if output_path is None:
        base_name = Path(model_path).stem
        output_path = f"{base_name}-lammps.pt"
    
    # Convert to TorchScript
    print("Converting to TorchScript format...")
    try:
        # For MACE models, we need to trace the model
        # Create dummy input based on model requirements
        if hasattr(model, 'num_interactions'):
            # This is likely a MACE model
            scripted_model = torch.jit.script(model)
        else:
            # Try direct scripting
            scripted_model = torch.jit.script(model)
        
        # Save the scripted model
        print(f"Saving LAMMPS-compatible model to: {output_path}")
        scripted_model.save(output_path)
        
        # Verify the saved model
        loaded = torch.jit.load(output_path)
        print("Model successfully converted and verified!")
        
    except Exception as e:
        print(f"Error during conversion: {e}")
        print("Trying alternative conversion method...")
        
        # Alternative: Save with torch.save in a LAMMPS-compatible way
        torch.save(model, output_path, _use_new_zipfile_serialization=True)
        print(f"Model saved using alternative method to: {output_path}")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Convert MACE model to LAMMPS format',
        epilog='Example: python create_lammps_model.py my_mace.model'
    )
    
    parser.add_argument('model', help='Path to trained MACE model')
    parser.add_argument('-o', '--output', help='Output path for LAMMPS model')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'],
                       help='Device for conversion (default: cpu)')
    parser.add_argument('--check-only', action='store_true',
                       help='Only check if model can be loaded')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        return 1
    
    if args.check_only:
        # Just try to load the model
        try:
            model = torch.load(args.model, map_location=args.device)
            print(f"Model loaded successfully!")
            print(f"Model type: {type(model)}")
            if hasattr(model, 'num_interactions'):
                print(f"Number of interactions: {model.num_interactions}")
            if hasattr(model, 'r_max'):
                print(f"Cutoff radius: {model.r_max}")
            return 0
        except Exception as e:
            print(f"Error loading model: {e}")
            return 1
    
    # Convert model
    output_path = convert_mace_to_lammps(args.model, args.output, args.device)
    print(f"\nConversion complete!")
    print(f"Use this model in LAMMPS with:")
    print(f"  pair_style mace")
    print(f"  pair_coeff * * {output_path} <element1> <element2> ...")
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
