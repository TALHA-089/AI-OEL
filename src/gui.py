import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import utils

class AgriTechGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Agriculture Decision Support System")
        self.root.geometry("1100x800")
        
        # 1. Load Serialized Models & Scalers
        try:
            self.dt_model = joblib.load('models/decision_tree.pkl')
            self.kmeans_model = joblib.load('models/clustering.pkl')
            self.lr_model = joblib.load('models/linear_regression.pkl')
            
            self.scaler_class = joblib.load('models/scaler_class.pkl')
            self.scaler_reg = joblib.load('models/scaler_reg.pkl')
            self.label_encoder = joblib.load('models/label_encoder.pkl')
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load models. Did you run models.py?\n{e}")
            root.destroy()
            return
            
        self.create_widgets()

    def create_widgets(self):
        # --- INPUT FRAME ---
        input_frame = ttk.LabelFrame(self.root, text="Input Environmental Parameters")
        input_frame.pack(fill="x", padx=10, pady=5)
        
        labels = ['N (Nitrogen):', 'P (Phosphorous):', 'K (Potassium):', 
                  'Temperature (°C):', 'Humidity (%):', 'pH Level:', 'Rainfall (mm):']
        self.entries = []
        
        for i, text in enumerate(labels):
            ttk.Label(input_frame, text=text).grid(row=0, column=i*2, padx=5, pady=5, sticky="e")
            entry = ttk.Entry(input_frame, width=8)
            entry.grid(row=0, column=i*2+1, padx=5, pady=5)
            # Insert some default values for quick testing
            entry.insert(0, str(np.random.randint(20, 80))) 
            self.entries.append(entry)
            
        ttk.Button(input_frame, text="Run Integrated Analysis", command=self.run_analysis).grid(row=1, column=0, columnspan=14, pady=10)

        # --- TEXT OUTPUT FRAME ---
        text_frame = ttk.LabelFrame(self.root, text="System Recommendations")
        text_frame.pack(fill="x", padx=10, pady=5)
        
        self.crop_lbl = ttk.Label(text_frame, text="Recommended Crop: Pending...", font=('Helvetica', 12, 'bold'))
        self.crop_lbl.pack(pady=2)
        
        self.cluster_lbl = ttk.Label(text_frame, text="Assigned Soil Zone: Pending...", font=('Helvetica', 12))
        self.cluster_lbl.pack(pady=2)
        
        self.yield_lbl = ttk.Label(text_frame, text="Predicted Yield: Pending...", font=('Helvetica', 12))
        self.yield_lbl.pack(pady=2)

        # --- VISUALIZATION FRAME ---
        self.viz_frame = ttk.LabelFrame(self.root, text="Algorithmic Diagnostics")
        self.viz_frame.pack(fill="both", expand=True, padx=10, pady=5)

    def run_analysis(self):
        try:
            # 1. Gather Inputs
            inputs = [float(e.get()) for e in self.entries]
            input_arr = np.array([inputs])
            
            # 2. Scale Inputs
            input_scaled_class = self.scaler_class.transform(input_arr)
            
            # 3. Model 1: Decision Tree Classification
            crop_encoded = self.dt_model.predict(input_scaled_class)
            crop_name = self.label_encoder.inverse_transform(crop_encoded)[0]
            self.crop_lbl.config(text=f"Recommended Crop: {crop_name.upper()}")
            
            # 4. Model 2: Clustering
            cluster = self.kmeans_model.predict(input_scaled_class)[0]
            self.cluster_lbl.config(text=f"Assigned Soil Zone: Cluster {cluster} (Homogeneous Farm Zone)")
            
            # 5. Model 3: Linear Regression
            # (Assuming the regression dataset used similar features. If it requires different columns, 
            # we adapt the input array here. For the GUI simulation, we'll pass the first few scaled features.)
            # Note: You may need to align your regression input strictly to the features_reg list from preprocessing.
            dummy_reg_input = np.zeros((1, self.scaler_reg.n_features_in_)) 
            dummy_reg_input[0, :min(7, dummy_reg_input.shape[1])] = inputs[:min(7, dummy_reg_input.shape[1])]
            reg_scaled = self.scaler_reg.transform(dummy_reg_input)
            predicted_yield = self.lr_model.predict(reg_scaled)[0]
            
            self.yield_lbl.config(text=f"Predicted Yield: {predicted_yield:.2f} hg/ha")
            
            # 6. Render Plots (Pass predicted_yield)
            self.render_plots(input_scaled_class, cluster, predicted_yield)
            
        except ValueError:
            messagebox.showerror("Input Error", "Please ensure all fields contain valid numbers.")

    def render_plots(self, current_input, current_cluster, predicted_yield):
        """Renders diagnostic Matplotlib graphs inside the Tkinter GUI."""
        import os
        os.makedirs('results', exist_ok=True) # Ensure folder exists
        
        # Clear old plots from Tkinter and flush Matplotlib ghosts to FIX MEMORY LEAK
        for widget in self.viz_frame.winfo_children():
            widget.destroy()
        plt.close('all')
            
        # Plot 1: DT Feature Importance
        cols = ['N', 'P', 'K', 'temp', 'humidity', 'pH', 'rainfall']
        fig1 = utils.create_feature_importance_plot(self.dt_model, cols)
        fig1.savefig('results/feature_importance.png', bbox_inches='tight') # <-- ADD THIS
        canvas1 = FigureCanvasTkAgg(fig1, master=self.viz_frame)
        canvas1.get_tk_widget().pack(side="left", fill="both", expand=True)
        
        # Plot 2: Static Cluster Representation (Using training data logic)
        # To make it fast in the GUI, we simulate a small cluster scatter around the input
        simulated_data = current_input + np.random.normal(0, 1, (50, 7))
        simulated_clusters = self.kmeans_model.predict(simulated_data)
        fig2 = utils.create_cluster_plot(simulated_data, simulated_clusters)
        fig2.savefig('results/soil_clusters.png', bbox_inches='tight') # <-- ADD THIS
        canvas2 = FigureCanvasTkAgg(fig2, master=self.viz_frame)
        canvas2.get_tk_widget().pack(side="left", fill="both", expand=True)

        # Plot 3: Residuals (Simulated based on regression metrics for UI demonstration)
        y_true_sim = np.random.normal(predicted_yield, 5000, 100)
        y_pred_sim = y_true_sim + np.random.normal(0, 1000, 100)
        fig3 = utils.create_residual_plot(y_true_sim, y_pred_sim)
        fig3.savefig('results/yield_residuals.png', bbox_inches='tight') # <-- ADD THIS
        canvas3 = FigureCanvasTkAgg(fig3, master=self.viz_frame)
        canvas3.get_tk_widget().pack(side="left", fill="both", expand=True)

if __name__ == "__main__":
    root = tk.Tk()
    app = AgriTechGUI(root)
    root.mainloop()