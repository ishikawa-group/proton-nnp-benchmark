import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
from scipy.stats import linregress

# Constants
BOLTZMANN_CONSTANT = 8.617e-5  # eV/K
FIGURE_SIZE = (12, 9)
FONT_SIZE = 18
LABEL_FONT_SIZE = 20
TICK_FONT_SIZE = 16

# Temperature points for analysis (K)
TEMPERATURE_POINTS = np.array([1000, 850, 700, 550, 400])

# Activation energy values (eV) for different models
ACTIVATION_ENERGIES = {
    'Experiment': 0.43,
    'MACE_MP': 0.256,
    'MACE_FT': 0.352,
    'Mattersim_MP': 0.585,
    'Mattersim_FT': 0.433
}

# Pre-exponential factor values (cm²/s) for different models
PRE_EXPONENTIAL_FACTORS = {
    'Experiment': 2.47e-3,
    'MACE_MP': 8.96e-4,
    'MACE_FT': 2.29e-3,
    'Mattersim_MP': 3.41e-2,
    'Mattersim_FT': 4.36e-3
}

# Visualization parameters for each model
MODEL_VISUAL_PARAMS = {
    'Experiment': {
        'color': 'black',
        'linestyle': '-',
        'marker': None,
        'zorder': 11,
        'markersize': 0,
        'linewidth': 2.5
    },
    'MACE_MP': {
        'color': 'blue',
        'linestyle': '--',
        'marker': 'o',
        'zorder': 6,
        'markersize': 10,
        'linewidth': 2.0
    },
    'MACE_FT': {
        'color': 'blue',
        'linestyle': '-',
        'marker': 's',
        'zorder': 7,
        'markersize': 9,
        'linewidth': 2.5
    },
    'Mattersim_MP': {
        'color': 'red',
        'linestyle': '--',
        'marker': '^',
        'zorder': 8,
        'markersize': 9,
        'linewidth': 2.0
    },
    'Mattersim_FT': {
        'color': 'red',
        'linestyle': '-',
        'marker': 'v',
        'zorder': 9,
        'markersize': 9,
        'linewidth': 2.0
    }
}


def calculate_diffusion_coefficient(temperature, pre_exp_factor, activation_energy, boltzmann_const):
    """Calculate diffusion coefficient using Arrhenius equation.
    
    Args:
        temperature: Temperature in Kelvin.
        pre_exp_factor: Pre-exponential factor (D0) in cm²/s.
        activation_energy: Activation energy (Ea) in eV.
        boltzmann_const: Boltzmann constant in eV/K.
        
    Returns:
        Diffusion coefficient in cm²/s.
    """
    return pre_exp_factor * np.exp(-activation_energy / (boltzmann_const * temperature))


def setup_plot_style():
    """Configure matplotlib plot style and parameters."""
    plt.figure(figsize=FIGURE_SIZE)
    plt.rcParams['font.size'] = FONT_SIZE
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['axes.linewidth'] = 1.5


def calculate_model_data():
    """Calculate diffusion coefficients for all models at specified temperatures.
    
    Returns:
        Dict containing x-axis values and ln(D) values for each model.
    """
    x_axis_values = {}
    ln_diffusion_data = {}
    
    for model_name in ACTIVATION_ENERGIES.keys():
        # Calculate 1000/T values for x-axis
        x_values = 1000 / TEMPERATURE_POINTS
        
        # Calculate diffusion coefficients
        diffusion_coeffs = np.array([
            calculate_diffusion_coefficient(
                temp, 
                PRE_EXPONENTIAL_FACTORS[model_name],
                ACTIVATION_ENERGIES[model_name],
                BOLTZMANN_CONSTANT
            ) for temp in TEMPERATURE_POINTS
        ])
        
        x_axis_values[model_name] = x_values
        ln_diffusion_data[model_name] = np.log(diffusion_coeffs)
    
    return x_axis_values, ln_diffusion_data


def plot_model_data(x_axis_values, ln_diffusion_data):
    """Plot fitted lines and data points for all models.
    
    Args:
        x_axis_values: Dictionary of x-axis values for each model.
        ln_diffusion_data: Dictionary of ln(D) values for each model.
        
    Returns:
        Dictionary of fitted parameters for each model.
    """
    # Create continuous x-axis for fitted lines
    x_continuous = np.linspace(0.95, 2.55, 100)
    fitted_parameters = {}
    
    for model_name, visual_params in MODEL_VISUAL_PARAMS.items():
        x_points = x_axis_values[model_name]
        y_points = ln_diffusion_data[model_name]
        
        # Perform linear regression
        slope, intercept, r_value, _, _ = linregress(x_points, y_points)
        
        # Calculate fitted line
        y_fitted = slope * x_continuous + intercept
        
        # Extract physical parameters
        activation_energy = -slope * BOLTZMANN_CONSTANT * 1000  # Convert to eV
        pre_exp_factor = np.exp(intercept)  # cm²/s
        
        # Store fitted parameters
        fitted_parameters[model_name] = {
            'Ea': activation_energy,
            'D0': pre_exp_factor,
            'R_squared': r_value**2
        }
        
        print(f"Model: {model_name}")
        print(f" Ea = {activation_energy:.3f} eV, D0 = {pre_exp_factor:.3e} cm²/s")
        
        # Plot fitted line
        plt.plot(x_continuous, y_fitted,
                color=visual_params['color'],
                linestyle=visual_params['linestyle'],
                linewidth=visual_params['linewidth'],
                zorder=visual_params['zorder'] - 0.5,
                alpha=0.8)
        
        # Plot data points (only for models with markers)
        if visual_params['marker'] is not None:
            plt.scatter(x_points, y_points,
                       color=visual_params['color'],
                       marker=visual_params['marker'],
                       s=visual_params['markersize']**2,
                       edgecolor='black',
                       linewidth=1.5,
                       zorder=visual_params['zorder'])
    
    return fitted_parameters


def add_temperature_grid():
    """Add vertical grid lines at temperature points."""
    temperature_x_values = 1000 / TEMPERATURE_POINTS
    for temp_x in temperature_x_values:
        plt.axvline(x=temp_x, color='lightgray', linestyle=':', linewidth=1, alpha=0.5)


def setup_axes():
    """Configure axes labels, limits, and tick marks."""
    # Set axis labels
    plt.xlabel('1000/T (K$^{-1}$)', fontsize=LABEL_FONT_SIZE, fontweight='bold')
    plt.ylabel('ln(D) (cm$^2$/sec)', fontsize=LABEL_FONT_SIZE, fontweight='bold')
    
    # Set axis limits
    plt.xlim(0.95, 2.55)
    plt.ylim(-22, -8)
    
    # Configure tick marks
    plt.gca().xaxis.set_major_locator(MultipleLocator(0.2))
    plt.gca().yaxis.set_major_locator(MultipleLocator(2))
    plt.gca().tick_params(axis='both', which='major', width=1.5, length=6, labelsize=TICK_FONT_SIZE)
    
    # Add top temperature axis
    ax1 = plt.gca()
    ax2 = ax1.twiny()
    temp_ticks = 1000 / TEMPERATURE_POINTS
    ax2.set_xlim(ax1.get_xlim())
    ax2.set_xticks(temp_ticks)
    ax2.set_xticklabels([f"{int(t)}" for t in TEMPERATURE_POINTS], 
                        fontsize=TICK_FONT_SIZE, fontweight='bold')
    ax2.set_xlabel("T (K)", fontsize=LABEL_FONT_SIZE, fontweight='bold')
    ax2.tick_params(axis='x', which='major', width=1.5, length=6)


def create_legend():
    """Create and add custom legend to the plot."""
    legend_elements = []
    
    for model_name, visual_params in MODEL_VISUAL_PARAMS.items():
        activation_energy = ACTIVATION_ENERGIES[model_name]
        pre_exp_factor = PRE_EXPONENTIAL_FACTORS[model_name]
        
        if visual_params['marker'] is not None:
            # Models with markers: show both line and marker
            legend_elements.append(
                Line2D([0], [0],
                       color=visual_params['color'],
                       linestyle=visual_params['linestyle'],
                       marker=visual_params['marker'],
                       markersize=visual_params['markersize'],
                       markerfacecolor=visual_params['color'],
                       markeredgecolor='black',
                       markeredgewidth=1.5,
                       linewidth=visual_params['linewidth'],
                       label=f"{model_name} (Ea={activation_energy:.3f} eV, "
                             f"D$_0$={pre_exp_factor:.2e} cm²/s)")
            )
        else:
            # Models without markers: show only line
            legend_elements.append(
                Line2D([0], [0],
                       color=visual_params['color'],
                       linestyle=visual_params['linestyle'],
                       linewidth=visual_params['linewidth'],
                       label=f"{model_name} (Ea={activation_energy:.3f} eV, "
                             f"D$_0$={pre_exp_factor:.2e} cm²/s)")
            )
    
    legend = plt.legend(handles=legend_elements,
                       loc='lower left',
                       frameon=True,
                       fontsize=FONT_SIZE,
                       framealpha=0.95,
                       edgecolor='gray')
    legend.get_frame().set_linewidth(1.5)


def finalize_plot():
    """Apply final plot formatting and save the figure."""
    plt.grid(True, axis='y', alpha=0.5)
    plt.grid(False, axis='x')
    
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig('arrhenius.png', dpi=300, bbox_inches='tight')


def main():
    """Main function to generate the Arrhenius plot."""
    # Setup plot style
    setup_plot_style()
    
    # Calculate model data
    x_axis_values, ln_diffusion_data = calculate_model_data()
    
    # Plot model data and get fitted parameters
    fitted_parameters = plot_model_data(x_axis_values, ln_diffusion_data)
    
    # Add temperature grid lines
    add_temperature_grid()
    
    # Setup axes
    setup_axes()
    
    # Create legend
    create_legend()
    
    # Finalize and save plot
    finalize_plot()
    
    print("\nPlot generated successfully: arrhenius.png")


if __name__ == "__main__":
    main()