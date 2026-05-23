import matplotlib.pyplot as plt
import numpy as np

def create_feature_importance_plot(model, feature_names):
    """Generates a horizontal bar chart for Decision Tree feature importances."""
    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
    importances = model.feature_importances_
    indices = np.argsort(importances)
    
    ax.barh(range(len(indices)), importances[indices], align='center', color='skyblue')
    ax.set_yticks(range(len(indices)), [feature_names[i] for i in indices])
    ax.set_title("Feature Importance (DT)")
    fig.tight_layout()
    return fig

def create_cluster_plot(X_scaled, clusters):
    """Generates a simple 2D scatter plot of the soil clusters."""
    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
    # Plotting using the first two principal components (or just first two features for simplicity)
    scatter = ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap='viridis', alpha=0.6)
    ax.set_title("Soil Profile Clusters (KNN/KMeans)")
    ax.set_xlabel("Feature 1 (Scaled)")
    ax.set_ylabel("Feature 2 (Scaled)")
    fig.tight_layout()
    return fig

def create_residual_plot(y_true, y_pred):
    """Generates a residual scatter plot for Linear Regression."""
    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
    residuals = y_true - y_pred
    ax.scatter(y_pred, residuals, alpha=0.5, color='coral')
    ax.axhline(0, color='black', linestyle='--', linewidth=1)
    ax.set_title("Yield Prediction Residuals")
    ax.set_xlabel("Predicted Yield")
    ax.set_ylabel("Residuals")
    fig.tight_layout()
    return fig