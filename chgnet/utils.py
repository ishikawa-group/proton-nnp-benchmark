import logging
from pathlib import Path

def setup_logging(output_dir, name='main'):
    """
    Set up unified logging configuration
    
    Args:
        output_dir: Output directory path
        name: Logger name
        
    Returns:
        logger: Configured logger
    """
    # Create logs directory
    log_dir = Path(output_dir) / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"{log_dir}/{name}.log"),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(name)