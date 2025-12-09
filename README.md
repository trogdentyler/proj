# GAD for ReLU Neural Networks

This repository contains the implementation and research artifacts for extending Generalized Aliasing Decomposition (GAD) to ReLU neural networks, completed as a CS 580 class project at Brigham Young University.

## Project Overview

Generalized Aliasing Decomposition (GAD) is a technique for analyzing the risk of linear models without labeled data. This project extends GAD to non-linear ReLU neural networks by expressing ReLU activations as matrix operators, allowing us to decompose and analyze neural network risk similarly to linear models.

## Repository Structure

```
.
├── README.md                    # This file
├── relu_net.ipynb              # Main Jupyter notebook with implementation
├── data/
│   └── abalone.csv             # Abalone dataset from UCI ML Repository
└── poster/
    ├── poster.tex              # LaTeX source for research poster
    ├── poster.pdf              # Compiled research poster
    ├── beamerthemegemini.sty   # Beamer theme files
    ├── beamercolorthemenott.sty
    ├── poster.bib              # Bibliography
    ├── Makefile                # Build automation for poster
    ├── logos/                  # BYU branding assets
    └── results/                # Generated figures and results
        └── sqr_imgs/
            ├── abalone-4919586_1280.jpg
            ├── distros.png     # Feature distributions
            └── result.png      # Main results plot
```

## Main Components

### `relu_net.ipynb`
The primary Jupyter notebook containing:
- **Data Loading & Preprocessing**: Loads the Abalone dataset, standardizes features, and splits data (90/10 train/test)
- **Network Architecture**: 
  - `Perceptron` class: A simple 3-layer ReLU neural network (input → hidden → output)
  - `ReLUNNGAD` class: Implements GAD decomposition for ReLU networks
- **Training Loop**: Trains multiple models with varying:
  - Input features: 1 to 6 features
  - Hidden layer neurons: 12 to 962 (in increments of 50)
- **GAD Analysis**: Computes GAD components (θ, A, P, I norms) for trained models
- **Visualization**: Generates plots showing:
  - Training loss vs. number of parameters
  - Test loss and GAD components vs. parameters
  - Interpolation threshold analysis

### Dataset (`data/abalone.csv`)
The Abalone dataset from UCI Machine Learning Repository containing:
- **4,177 samples** with **8 features**: Sex, Length, Diameter, Height, Whole weight, Shucked weight, Viscera weight, Shell weight
- **Target**: Number of rings (age prediction)
- Features are standardized to zero mean and unit variance
- Target is normalized to [0,1] range

### Poster (`poster/`)
Research poster presenting:
- Mathematical formulation of GAD for ReLU networks
- Experimental setup and methodology
- Results showing correlation between GAD risk bound and true risk
- Analysis of aliasing effects near interpolation threshold

## Key Findings

1. **GAD Risk Bound Correlation**: The GAD risk bound correlates with the true test risk, suggesting GAD can estimate ReLU network performance without labeled data
2. **Parameter Norm Contribution**: As model complexity increases, parameter norm significantly contributes to overall risk
3. **Aliasing Behavior**: Squared aliasing norm decreases before the interpolation threshold and increases after, potentially indicating optimal model size

## Requirements

The notebook uses the following Python packages:
- PyTorch (with MPS support for Apple Silicon)
- NumPy
- Pandas
- Matplotlib
- tqdm

## Usage

1. Open `relu_net.ipynb` in Jupyter or VS Code
2. Run cells sequentially to:
   - Load and preprocess the Abalone dataset
   - Train ReLU networks with varying architectures
   - Compute GAD decompositions
   - Generate visualizations

## Mathematical Framework

The project expresses a ReLU neural network as:

**η_L = W_L D_{L-1} W_{L-1} ⋯ D_1 W_1 x**

where D_i are diagonal matrices representing ReLU activations. This formulation enables GAD analysis through the risk decomposition:

**R_θ ≤ ||M||² ||E_θ||² ||θ||²**

## Future Work

- Evaluate on larger, more complex datasets
- Explore deeper network architectures
- Investigate aliasing role in neural network risk
- Extend to other activation functions
- Conduct additional experiments:
  - Larger output subspaces
  - Fixed modeled input with varying hidden layer size
  - Variable modeled input with fixed hidden layer size

## Author

Tyler Trogden  
Brigham Young University  
Email: trogdent@byu.edu  
GitHub: [trogdentyler/dnn-topology](https://github.com/trogdentyler/dnn-topology)

## References

1. Mark K. Transtrum, et al. (2024). eGAD! double descent is explained by Generalized Aliasing Decomposition. arXiv:2408.08294
2. Zhengqi Liu, et al. (2024). Neural Networks with Trainable Matrix Activation Functions. arXiv:2109.09948
3. Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. Irvine, CA: University of California

## License

This project was completed as coursework for CS 580 at Brigham Young University.
