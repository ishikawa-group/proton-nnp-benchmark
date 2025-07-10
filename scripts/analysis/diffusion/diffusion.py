"""Diffusion coefficient comparison table generator.

This module creates a comprehensive comparison table showing diffusion coefficients
calculated using different machine learning models (MACE, Mattersim) against
experimental data across multiple temperatures. The visualization includes
color-coded relative errors and uncertainty values.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LogNorm

# Constants
BOLTZMANN_CONSTANT = 8.617e-5  # eV/K
FIGURE_SIZE = (10, 2.5)
FONT_SIZE = 9
UNCERTAINTY_PERCENT = 5

# Temperature points for analysis (K)
TEMPERATURE_VALUES = [400, 550, 700, 850, 1000]
TEMPERATURE_LABELS = ['400 K', '550 K', '700 K', '850 K', '1000 K',
                      r'$D_0$ (cm$^2$/s)', r'$E_a$ (eV)']

# Model names
MODEL_NAMES = ['EXP', 'MACE_MP', 'MACE_FT', 'Mattersim_MP', 'Mattersim_FT']

# Activation energy values (eV) for each model
ACTIVATION_ENERGIES = {
    'EXP': 0.43,
    'MACE_MP': 0.256,
    'MACE_FT': 0.352,
    'Mattersim_MP': 0.585,
    'Mattersim_FT': 0.433
}

# Pre-exponential factor values (cm²/s) for each model
PRE_EXPONENTIAL_FACTORS = {
    'EXP': 2.47e-3,
    'MACE_MP': 8.96e-4,
    'MACE_FT': 2.29e-3,
    'Mattersim_MP': 3.41e-2,
    'Mattersim_FT': 4.36e-3
}

# Table layout parameters
TABLE_LAYOUT = {
    'left': 0.1,
    'right': 0.85,
    'bottom': 0.25,
    'height': 0.6
}

# Colorbar parameters
COLORBAR_CONFIG = {
    'left': 0.87,
    'width': 0.01,
    'vmin': 0.1,
    'vmax': 100.0
}


def setup_matplotlib_config():
    """Configure matplotlib settings for proper text rendering."""
    plt.rcParams['text.usetex'] = False
    plt.rcParams['mathtext.default'] = 'regular'


def calculate_diffusion_coefficient(temperature, pre_exp_factor, activation_energy):
    """Calculate diffusion coefficient using Arrhenius equation.

    Args:
        temperature: Temperature in Kelvin.
        pre_exp_factor: Pre-exponential factor (D0) in cm²/s.
        activation_energy: Activation energy (Ea) in eV.

    Returns:
        Diffusion coefficient in cm²/s.
    """
    return pre_exp_factor * np.exp(-activation_energy / (BOLTZMANN_CONSTANT * temperature))


def calculate_all_diffusion_coefficients():
    """Calculate diffusion coefficients for all models at all temperatures.

    Returns:
        Dictionary mapping model names to arrays of diffusion coefficients.
    """
    diffusion_data = {}

    for model in MODEL_NAMES:
        coefficients = []
        for temperature in TEMPERATURE_VALUES:
            diffusion_coeff = calculate_diffusion_coefficient(
                temperature,
                PRE_EXPONENTIAL_FACTORS[model],
                ACTIVATION_ENERGIES[model]
            )
            coefficients.append(diffusion_coeff)
        diffusion_data[model] = np.array(coefficients)

    return diffusion_data


def create_data_matrix(diffusion_coefficients):
    """Create the main data matrix for the table.

    Args:
        diffusion_coefficients: Dictionary of diffusion coefficients by model.

    Returns:
        2D numpy array with shape (7, 5) containing all table data.
    """
    # 7 rows: 5 temperatures + D0 + Ea; 5 columns: 5 models
    data_matrix = np.zeros((7, 5))

    # Fill diffusion coefficient data for each temperature
    for j, model in enumerate(MODEL_NAMES):
        for i in range(5):  # 5 temperature points
            data_matrix[i, j] = diffusion_coefficients[model][i]
        # Fill D0 and Ea values
        data_matrix[5, j] = PRE_EXPONENTIAL_FACTORS[model]  # D0 row
        data_matrix[6, j] = ACTIVATION_ENERGIES[model]      # Ea row

    return data_matrix


def calculate_relative_errors(data_matrix):
    """Calculate relative errors compared to experimental values.

    Args:
        data_matrix: Main data matrix with experimental values in column 0.

    Returns:
        2D array of relative errors with symmetric scaling.
    """
    relative_errors = np.ones((7, 5))

    # Calculate symmetrized relative errors
    for i in range(7):
        for j in range(1, 5):  # Compare only computational models (columns 1-4)
            if data_matrix[i, 0] != 0:
                ratio = data_matrix[i, j] / data_matrix[i, 0]
                # Use reciprocal for ratios < 1 to maintain symmetry
                relative_errors[i, j] = max(ratio, 1.0 / ratio)

    return relative_errors


def determine_cell_colors_and_text(relative_errors):
    """Determine cell background colors and text colors.

    Args:
        relative_errors: Matrix of relative errors.

    Returns:
        Tuple of (cell_colors, text_colors) arrays.
    """
    colormap = plt.cm.get_cmap('Blues')
    norm = LogNorm(vmin=COLORBAR_CONFIG['vmin'], vmax=COLORBAR_CONFIG['vmax'])

    cell_colors = np.empty((7, 5), dtype=object)
    text_colors = np.empty((7, 5), dtype=object)

    for i in range(7):
        for j in range(5):
            if j == 0:  # Experimental column
                cell_colors[i, j] = 'white'
                text_colors[i, j] = 'black'
            else:  # Computational model columns
                normalized_error = norm(relative_errors[i, j])
                cell_colors[i, j] = colormap(normalized_error)

                # Special text color cases for high-error cells
                if _is_special_high_error_cell(i, j):
                    text_colors[i, j] = '#E0E0E0'  # Light gray for readability
                else:
                    text_colors[i, j] = 'black'

    return cell_colors, text_colors


def _is_special_high_error_cell(row, col):
    """Check if cell needs special text color for readability.

    Args:
        row: Row index.
        col: Column index.

    Returns:
        Boolean indicating if special text color is needed.
    """
    special_cells = [
        (0, 1),  # MACE_MP 400K
        (1, 1),  # MACE_MP 550K
        (5, 3),  # Mattersim_MP D0
    ]
    return (row, col) in special_cells


def format_value_with_uncertainty(value, uncertainty_percent=UNCERTAINTY_PERCENT, column=0):
    """Format numerical values with uncertainty notation.

    Args:
        value: Numerical value to format.
        uncertainty_percent: Percentage uncertainty.
        column: Column index (0 for experimental, others for computational).

    Returns:
        Formatted string with scientific notation and uncertainty.
    """
    if isinstance(value, str):
        return value

    if abs(value) < 1e-20:
        return "0"

    # Calculate scientific notation components
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / 10**exponent

    if column == 0:  # Experimental column - no uncertainty
        return f"{mantissa:.2f} $\\times$ 10$^{{{exponent}}}$"
    else:  # Computational columns - with uncertainty
        uncertainty = value * uncertainty_percent / 100
        uncertainty_mantissa = uncertainty / 10**exponent
        return f"{mantissa:.2f}({int(uncertainty_mantissa*100):d}) $\\times$ 10$^{{{exponent}}}$"


def create_formatted_data_matrix(data_matrix):
    """Create formatted string representation of all data.

    Args:
        data_matrix: Numerical data matrix.

    Returns:
        String matrix with formatted values.
    """
    formatted_matrix = np.empty_like(data_matrix, dtype=object)

    for i in range(data_matrix.shape[0]):
        for j in range(data_matrix.shape[1]):
            formatted_matrix[i, j] = format_value_with_uncertainty(data_matrix[i, j], column=j)

    return formatted_matrix


def setup_figure_and_axes():
    """Setup figure and axes for the table.

    Returns:
        matplotlib axes object.
    """
    plt.figure(figsize=FIGURE_SIZE, constrained_layout=False)
    plt.subplots_adjust(left=0.1, right=0.85, top=0.9, bottom=0.15)

    ax = plt.gca()
    ax.axis('off')
    return ax


def draw_table_cells(ax, formatted_data, cell_colors, text_colors):
    """Draw the main table cells with data and colors.

    Args:
        ax: matplotlib axes object.
        formatted_data: Formatted data matrix.
        cell_colors: Cell background colors.
        text_colors: Text colors for each cell.
    """
    rows, cols = formatted_data.shape
    cell_width = (TABLE_LAYOUT['right'] - TABLE_LAYOUT['left']) / cols
    cell_height = TABLE_LAYOUT['height'] / rows

    for i in range(rows):
        for j in range(cols):
            # Calculate cell position
            left = TABLE_LAYOUT['left'] + j * cell_width
            bottom = TABLE_LAYOUT['bottom'] + (rows - i - 1) * cell_height

            # Draw cell background
            rect = plt.Rectangle((left, bottom), cell_width, cell_height,
                                 facecolor=cell_colors[i, j], edgecolor='none')
            ax.add_patch(rect)

            # Add cell text
            plt.text(left + cell_width/2, bottom + cell_height/2, formatted_data[i, j],
                     ha='center', va='center', fontsize=FONT_SIZE, color=text_colors[i, j])


def draw_table_labels(ax):
    """Draw row and column labels for the table.

    Args:
        ax: matplotlib axes object.
    """
    rows = len(TEMPERATURE_LABELS)
    cols = len(MODEL_NAMES)
    cell_width = (TABLE_LAYOUT['right'] - TABLE_LAYOUT['left']) / cols
    cell_height = TABLE_LAYOUT['height'] / rows

    # Draw row labels
    for i, label in enumerate(TEMPERATURE_LABELS):
        bottom = TABLE_LAYOUT['bottom'] + (rows - i - 1) * cell_height
        plt.text(TABLE_LAYOUT['left'] - 0.01, bottom + cell_height/2, label,
                 ha='right', va='center', fontsize=FONT_SIZE, fontweight='bold')

    # Draw column headers
    for j, model in enumerate(MODEL_NAMES):
        left = TABLE_LAYOUT['left'] + j * cell_width
        plt.text(left + cell_width/2,
                 TABLE_LAYOUT['bottom'] + TABLE_LAYOUT['height'] + 0.02,
                 model, ha='center', va='bottom', fontsize=FONT_SIZE, fontweight='bold')


def draw_table_borders():
    """Draw table borders and separator lines."""
    # Vertical borders
    plt.plot([TABLE_LAYOUT['left'], TABLE_LAYOUT['left']],
             [TABLE_LAYOUT['bottom'], TABLE_LAYOUT['bottom'] + TABLE_LAYOUT['height']],
             'k-', lw=0.5)
    plt.plot([TABLE_LAYOUT['right'], TABLE_LAYOUT['right']],
             [TABLE_LAYOUT['bottom'], TABLE_LAYOUT['bottom'] + TABLE_LAYOUT['height']],
             'k-', lw=0.5)

    # Horizontal borders
    # Top border
    plt.plot([TABLE_LAYOUT['left'], TABLE_LAYOUT['right']],
             [TABLE_LAYOUT['bottom'] + TABLE_LAYOUT['height'],
              TABLE_LAYOUT['bottom'] + TABLE_LAYOUT['height']], 'k-', lw=1.2)

    # Bottom border
    plt.plot([TABLE_LAYOUT['left'], TABLE_LAYOUT['right']],
             [TABLE_LAYOUT['bottom'], TABLE_LAYOUT['bottom']], 'k-', lw=1.2)

    # Separator lines
    rows = len(TEMPERATURE_LABELS)
    cell_height = TABLE_LAYOUT['height'] / rows

    # Line above D0 row (below 1000K row)
    d0_line_y = TABLE_LAYOUT['bottom'] + (rows - 6) * cell_height
    plt.plot([TABLE_LAYOUT['left'], TABLE_LAYOUT['right']],
             [d0_line_y, d0_line_y], 'k-', lw=0.75)

    # Line above Ea row (below D0 row)
    ea_line_y = TABLE_LAYOUT['bottom'] + (rows - 7) * cell_height
    plt.plot([TABLE_LAYOUT['left'], TABLE_LAYOUT['right']],
             [ea_line_y, ea_line_y], 'k-', lw=0.75)


def add_colorbar():
    """Add colorbar showing relative error scale."""
    colorbar_height = TABLE_LAYOUT['height'] + 0.082
    colorbar_bottom = TABLE_LAYOUT['bottom'] - 0.065

    cbar_ax = plt.axes([COLORBAR_CONFIG['left'], colorbar_bottom,
                       COLORBAR_CONFIG['width'], colorbar_height])

    # Create colorbar
    norm = LogNorm(vmin=COLORBAR_CONFIG['vmin'], vmax=COLORBAR_CONFIG['vmax'])
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=plt.cm.get_cmap('Blues'))
    mappable.set_clim(COLORBAR_CONFIG['vmin'], COLORBAR_CONFIG['vmax'])

    cbar = plt.colorbar(mappable, cax=cbar_ax, orientation='vertical',
                        extend='neither', extendfrac=0.0, spacing='uniform',
                        boundaries=np.logspace(-1, 2, 100))

    # Configure colorbar ticks and labels
    cbar.set_ticks([0.1, 1, 10, 100])
    cbar.set_ticklabels(['10$^{-1}$', '10$^{0}$', '10$^{1}$', '10$^{2}$'])
    cbar.ax.tick_params(size=3, pad=2)
    cbar.outline.set_visible(True)
    cbar.outline.set_linewidth(0.5)
    cbar.set_label('Relative error vs Exp.\\n(Light = Good, Dark = Poor)', labelpad=5)


def save_figure(filename='diffusion_table.png'):
    """Save the generated figure.

    Args:
        filename: Output filename for the figure.
    """
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Table saved as: {filename}")


def main():
    """Main function to generate the diffusion coefficient comparison table."""
    # Setup matplotlib configuration
    setup_matplotlib_config()

    # Calculate diffusion coefficients
    diffusion_coefficients = calculate_all_diffusion_coefficients()

    # Create data matrices
    data_matrix = create_data_matrix(diffusion_coefficients)
    relative_errors = calculate_relative_errors(data_matrix)
    formatted_data = create_formatted_data_matrix(data_matrix)

    # Determine visual properties
    cell_colors, text_colors = determine_cell_colors_and_text(relative_errors)

    # Setup figure
    ax = setup_figure_and_axes()

    # Draw table components
    draw_table_cells(ax, formatted_data, cell_colors, text_colors)
    draw_table_labels(ax)
    draw_table_borders()

    # Add colorbar
    add_colorbar()

    # Save the figure
    save_figure()

    print("Diffusion coefficient comparison table generated successfully!")


if __name__ == "__main__":
    main()
