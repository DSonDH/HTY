import torch
import numpy as np
import shap

# Assume input_dim is the number of features in your dataset
input_dim = 10
model = SimpleNN(input_dim)

# Load your trained model weights
# model.load_state_dict(torch.load('model_weights.pth'))
# model.eval()

def model_predict(input_data):
    # Ensure the model is in evaluation mode
    model.eval() 
   
    # Perform a forward pass
    with torch.no_grad():
        predictions = model(input_tensor).numpy()
    
    return predictions

# Generate some sample data
# For example, X_sample could be a subset of your training data
X_sample = np.random.randn(100, input_dim)

# Create a SHAP explainer
explainer = shap.KernelExplainer(model_predict, X_sample)

# Generate some new data for which you want explanations
X_new = np.random.randn(10, input_dim)

# Get SHAP values
shap_values = explainer.shap_values(X_new)

# Plot the SHAP values
shap.summary_plot(shap_values, X_new)
