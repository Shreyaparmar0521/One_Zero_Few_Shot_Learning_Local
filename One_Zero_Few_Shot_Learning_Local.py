import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from collections import defaultdict
import io
import os

# Model Components
class MetricEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim, num_heads=4):
        super().__init__()
        self.embedding_dim = embedding_dim
        
        # Novel hierarchical feature extraction
        self.feature_pyramid = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, embedding_dim // 2**i),
                nn.LayerNorm(embedding_dim // 2**i),
                nn.ReLU()
            ) for i in range(3)
        ])
        
        # Cross-scale attention mechanism
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # Adaptive feature fusion
        self.fusion_gates = nn.Sequential(
            nn.Linear(embedding_dim * 3, 3),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, x):
        # Ensure x is 2D
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        # Extract multi-scale features
        features = [layer(x) for layer in self.feature_pyramid]
        
        # Align feature dimensions
        aligned_features = []
        for feat in features:
            if feat.size(-1) != self.embedding_dim:
                feat = F.linear(
                    feat, 
                    torch.randn(self.embedding_dim, feat.size(-1), device=feat.device)
                )
            aligned_features.append(feat)
        
        # Stack features for cross-attention
        stacked_features = torch.stack(aligned_features, dim=1)
        
        # Apply cross-scale attention
        attended_features, _ = self.cross_attention(
            stacked_features, 
            stacked_features, 
            stacked_features
        )
        
        # Compute adaptive fusion weights
        fusion_weights = self.fusion_gates(
            torch.cat([f.mean(1) for f in torch.split(attended_features, 1, dim=1)], dim=-1)
        )
        
        # Weighted feature fusion
        fused_features = sum([w * f.squeeze(1) for w, f in zip(
            fusion_weights.split(1, dim=-1),
            torch.split(attended_features, 1, dim=1)
        )])
        
        return fused_features

class AdaptivePrototypeNetwork(nn.Module):
    def __init__(self, input_dim, embedding_dim):
        super().__init__()
        self.encoder = MetricEncoder(input_dim, embedding_dim)
        
        # Dynamic prototype generation
        self.prototype_generator = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        # Relation network for similarity learning
        self.relation_network = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 1),
            nn.Sigmoid()
        )
    
    def generate_prototypes(self, support_set):
        # Ensure support_set is 2D
        if support_set.dim() == 1:
            support_set = support_set.unsqueeze(0)
        
        # Encode support samples
        support_features = self.encoder(support_set)
        
        # Compute mean prototype
        prototype = support_features.mean(0)
        
        # Generate adaptive prototype
        prototype = self.prototype_generator(prototype)
        
        return prototype
    
    def compute_similarity(self, query_features, prototype):
        # Ensure query_features is 2D
        if query_features.dim() == 1:
            query_features = query_features.unsqueeze(0)
        
        # Concatenate query features with prototype
        relation_pairs = torch.cat([
            query_features,
            prototype.expand(query_features.size(0), -1)
        ], dim=-1)
        
        # Compute similarity scores
        similarity = self.relation_network(relation_pairs)
        return similarity
    
    def forward(self, query, support_set=None, zero_shot=False):
        # Ensure query is 2D
        if query.dim() == 1:
            query = query.unsqueeze(0)
        
        # Encode query samples
        query_features = self.encoder(query)
        
        if zero_shot:
            # Generate prototypes from learned prior
            prototypes = self.prototype_generator(
                torch.randn_like(query_features.mean(0))
            )
        else:
            # Generate prototypes from support set
            prototypes = self.generate_prototypes(support_set)
        
        # Compute similarities
        similarities = self.compute_similarity(query_features, prototypes)
        return similarities

class FewShotLearner:
    def __init__(self, input_dim, embedding_dim):
        self.model = AdaptivePrototypeNetwork(input_dim, embedding_dim)
        self.optimizer = torch.optim.Adam(self.model.parameters())
        
    def train_episode(self, support_set, query_set, labels):
        # Ensure correct dimensions
        if support_set.dim() == 1:
            support_set = support_set.unsqueeze(0)
        if query_set.dim() == 1:
            query_set = query_set.unsqueeze(0)
        
        # Validate input shapes
        if support_set.size(1) != query_set.size(1):
            raise ValueError(f"Dimension mismatch: support set {support_set.shape}, query set {query_set.shape}")
        
        # Ensure consistent data type
        support_set = support_set.float()
        query_set = query_set.float()
        labels = labels.float()
        
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        try:
            predictions = self.model(query_set, support_set)
            
            # Ensure predictions match labels shape
            predictions = predictions.view_as(labels)
            
            # Compute loss
            loss = F.binary_cross_entropy(predictions, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            return loss.item()
        
        except Exception as e:
            print(f"Error in training episode: {e}")
            raise ValueError(f"Training failed: {str(e)}")
    
    def evaluate(self, query_set, support_set=None, zero_shot=False):
        self.model.eval()
        with torch.no_grad():
            # Ensure correct dimensions
            query_set = query_set.view(query_set.size(0), -1)
            
            if support_set is not None:
                support_set = support_set.view(support_set.size(0), -1)
            
            predictions = self.model(
                query_set,
                support_set,
                zero_shot=zero_shot
            )
        return predictions

def create_episodes(data, num_episodes, k_shot):
    """
    Generate training episodes with robust error handling.
    
    Args:
    - data (torch.Tensor): Input data tensor
    - num_episodes (int): Number of episodes to generate
    - k_shot (int): Number of support samples per episode
    
    Returns:
    List of episodes, where each episode is (support_set, query_set)
    """
    # Validate input
    if data is None:
        raise ValueError("Input data cannot be None")
    
    # Ensure 2D tensor
    if data.dim() == 1:
        data = data.unsqueeze(0)
    
    if len(data) < k_shot + 15:
        raise ValueError(f"Insufficient data. Need at least {k_shot + 15} samples.")
    
    episodes = []
    for _ in range(num_episodes):
        try:
            # Random sampling for support and query sets
            indices = np.random.permutation(len(data))
            
            # Slice indices
            support_indices = indices[:k_shot]
            query_indices = indices[k_shot:k_shot+15]
            
            # Extract support and query sets
            support_set = data[support_indices]
            query_set = data[query_indices]
            
            # Ensure 2D tensors
            support_set = support_set.view(k_shot, -1)
            query_set = query_set.view(-1, data.size(-1))
            
            episodes.append((support_set, query_set))
        
        except Exception as e:
            print(f"Error generating episode: {e}")
            # Fallback to deterministic sampling if random fails
            support_indices = list(range(k_shot))
            query_indices = list(range(k_shot, k_shot+15))
            
            fallback_support = data[support_indices]
            fallback_query = data[query_indices]
            
            fallback_support = fallback_support.view(k_shot, -1)
            fallback_query = fallback_query.view(-1, data.size(-1))
            
            episodes.append((fallback_support, fallback_query))
    
    if not episodes:
        raise ValueError("Failed to generate any training episodes")
    
    return episodes

def train_and_evaluate(learner, train_episodes, test_episodes, num_epochs=100):
    metrics = defaultdict(list)
    
    for epoch in range(num_epochs):
        # Training
        train_losses = []
        for support_set, query_set in train_episodes:
            labels = torch.randint(0, 2, (len(query_set), 1)).float()
            loss = learner.train_episode(support_set, query_set, labels)
            train_losses.append(loss)
        
        # Evaluation
        zero_shot_acc = evaluate_zero_shot(learner, test_episodes)
        one_shot_acc = evaluate_one_shot(learner, test_episodes)
        few_shot_acc = evaluate_few_shot(learner, test_episodes, k_shot=5)
        
        metrics['train_loss'].append(np.mean(train_losses))
        metrics['zero_shot_acc'].append(zero_shot_acc)
        metrics['one_shot_acc'].append(one_shot_acc)
        metrics['few_shot_acc'].append(few_shot_acc)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}")
            print(f"Train Loss: {metrics['train_loss'][-1]:.4f}")
            print(f"Zero-Shot Accuracy: {zero_shot_acc:.4f}")
            print(f"One-Shot Accuracy: {one_shot_acc:.4f}")
            print(f"Few-Shot Accuracy: {few_shot_acc:.4f}")
    
    return metrics

def evaluate_zero_shot(learner, episodes):
    accuracies = []
    for _, query_set in episodes:
        predictions = learner.evaluate(query_set, zero_shot=True)
        labels = torch.randint(0, 2, (len(query_set), 1)).float()
        acc = ((predictions > 0.5).float() == labels).float().mean()
        accuracies.append(acc.item())
    return np.mean(accuracies)

def evaluate_one_shot(learner, episodes):
    accuracies = []
    for support_set, query_set in episodes:
        predictions = learner.evaluate(query_set, support_set[:1])  # Take only one sample
        labels = torch.randint(0, 2, (len(query_set), 1)).float()
        acc = ((predictions > 0.5).float() == labels).float().mean()
        accuracies.append(acc.item())
    return np.mean(accuracies)

def evaluate_few_shot(learner, episodes, k_shot=5):
    accuracies = []
    for support_set, query_set in episodes:
        if len(support_set) >= k_shot:
            predictions = learner.evaluate(query_set, support_set[:k_shot])  # Take k samples
            labels = torch.randint(0, 2, (len(query_set), 1)).float()
            acc = ((predictions > 0.5).float() == labels).float().mean()
            accuracies.append(acc.item())
    return np.mean(accuracies) if accuracies else 0.0

# Image Processing Functions
def preprocess_image(image_path, target_size=(28, 28)):
    """Preprocess an image for the model."""
    try:
        image = Image.open(image_path).convert('L')  # Convert to grayscale
        image = image.resize(target_size)
        image_array = np.array(image) / 255.0  # Normalize to [0, 1]
        image_tensor = torch.tensor(image_array.flatten(), dtype=torch.float32)
        return image_tensor
    except Exception as e:
        print(f"Error processing image {image_path}: {str(e)}")
        return None

def load_image_folder(folder_path, target_size=(28, 28)):
    """Load all images from a folder."""
    images = []
    file_paths = []
    
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path) and any(filename.lower().endswith(ext) for ext in valid_extensions):
            image_tensor = preprocess_image(file_path, target_size)
            if image_tensor is not None:
                images.append(image_tensor)
                file_paths.append(file_path)
    
    if images:
        return torch.stack(images), file_paths
    return None, []

# GUI Application
class FewShotLearningGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Few-Shot Learning System")
        self.root.geometry("1200x800")
        
        # Initialize model
        self.model = None
        self.training_history = {
            'train_loss': [], 
            'zero_shot_acc': [], 
            'one_shot_acc': [], 
            'few_shot_acc': []
        }
        
        # Initialize data attribute with None or an empty tensor
        self.data = torch.randn(1000, 784)  # Default synthetic data
        
        # Initialize image data
        self.support_images = None
        self.query_image = None
        self.support_image_paths = []
        self.query_image_path = None
        
        # Image preprocessing parameters
        self.image_size = (28, 28)  # Default for demonstration
        
        self.create_gui()

        
    def create_gui(self):
        # Create main container
        self.main_container = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Left panel for controls
        self.left_panel = ttk.Frame(self.main_container)
        self.main_container.add(self.left_panel)
        
        # Right panel for visualizations
        self.right_panel = ttk.Frame(self.main_container)
        self.main_container.add(self.right_panel)
        
        self.setup_left_panel()
        self.setup_right_panel()
        
    def setup_left_panel(self):
        # Model Configuration Frame
        config_frame = ttk.LabelFrame(self.left_panel, text="Model Configuration", padding=10)
        config_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(config_frame, text="Input Dimension:").grid(row=0, column=0, sticky=tk.W)
        self.input_dim_var = tk.StringVar(value="784")  # 28x28 for images
        ttk.Entry(config_frame, textvariable=self.input_dim_var).grid(row=0, column=1, padx=5)
        
        ttk.Label(config_frame, text="Embedding Dimension:").grid(row=1, column=0, sticky=tk.W)
        self.embedding_dim_var = tk.StringVar(value="256")
        ttk.Entry(config_frame, textvariable=self.embedding_dim_var).grid(row=1, column=1, padx=5)
        
        # Training Parameters Frame
        train_frame = ttk.LabelFrame(self.left_panel, text="Training Parameters", padding=10)
        train_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(train_frame, text="Number of Episodes:").grid(row=0, column=0, sticky=tk.W)
        self.episodes_var = tk.StringVar(value="1000")
        ttk.Entry(train_frame, textvariable=self.episodes_var).grid(row=0, column=1, padx=5)
        
        ttk.Label(train_frame, text="Number of Epochs:").grid(row=1, column=0, sticky=tk.W)
        self.epochs_var = tk.StringVar(value="100")
        ttk.Entry(train_frame, textvariable=self.epochs_var).grid(row=1, column=1, padx=5)
        
        ttk.Label(train_frame, text="K-Shot Value:").grid(row=2, column=0, sticky=tk.W)
        self.k_shot_var = tk.StringVar(value="5")
        ttk.Entry(train_frame, textvariable=self.k_shot_var).grid(row=2, column=1, padx=5)
        
        # Image Options Frame
        image_frame = ttk.LabelFrame(self.left_panel, text="Image Options", padding=10)
        image_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(image_frame, text="Load Support Images", command=self.load_support_images).grid(row=0, column=0, padx=5, pady=2)
        self.support_count_var = tk.StringVar(value="No images loaded")
        ttk.Label(image_frame, textvariable=self.support_count_var).grid(row=0, column=1, sticky=tk.W)
        
        ttk.Button(image_frame, text="Load Query Image", command=self.load_query_image).grid(row=1, column=0, padx=5, pady=2)
        self.query_status_var = tk.StringVar(value="No image loaded")
        ttk.Label(image_frame, textvariable=self.query_status_var).grid(row=1, column=1, sticky=tk.W)
        
        # Buttons Frame
        button_frame = ttk.Frame(self.left_panel)
        button_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(button_frame, text="Initialize Model", command=self.initialize_model).pack(fill=tk.X, pady=2)
        ttk.Button(button_frame, text="Load Synthetic Data", command=self.load_data).pack(fill=tk.X, pady=2)
        ttk.Button(button_frame, text="Train Model", command=self.train_model).pack(fill=tk.X, pady=2)
        ttk.Button(button_frame, text="Run Zero-Shot", command=self.run_zero_shot).pack(fill=tk.X, pady=2)
        ttk.Button(button_frame, text="Run One-Shot", command=self.run_one_shot).pack(fill=tk.X, pady=2)
        ttk.Button(button_frame, text="Run Few-Shot", command=self.run_few_shot).pack(fill=tk.X, pady=2)
        ttk.Button(button_frame, text="Test with Images", command=self.test_with_images).pack(fill=tk.X, pady=2)
        
        # Status Frame
        self.status_frame = ttk.LabelFrame(self.left_panel, text="Status", padding=10)
        self.status_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self.status_frame, textvariable=self.status_var).pack()
        
        # Progress Bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.left_panel, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, padx=5, pady=5)
        
    def setup_right_panel(self):
        # Create notebook for multiple visualizations
        self.notebook = ttk.Notebook(self.right_panel)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Training Progress Tab
        self.training_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.training_frame, text="Training Progress")
        
        # Results Tab
        self.results_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.results_frame, text="Results")
        
        # Image Preview Tab
        self.image_preview_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.image_preview_frame, text="Image Preview")
        
        # Initialize plots and preview area
        self.setup_training_plots()
        self.setup_results_plots()
        self.setup_image_preview()
        
    def setup_training_plots(self):
        self.training_fig = Figure(figsize=(6, 4))
        self.training_canvas = FigureCanvasTkAgg(self.training_fig, master=self.training_frame)
        self.training_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Create subplots
        self.loss_plot = self.training_fig.add_subplot(211)
        self.acc_plot = self.training_fig.add_subplot(212)
        
        self.training_fig.tight_layout()
        
    def setup_results_plots(self):
        self.results_fig = Figure(figsize=(6, 4))
        self.results_canvas = FigureCanvasTkAgg(self.results_fig, master=self.results_frame)
        self.results_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.results_plot = self.results_fig.add_subplot(111)
        self.results_fig.tight_layout()
        
    def setup_image_preview(self):
        # Create frames for preview
        preview_container = ttk.Frame(self.image_preview_frame)
        preview_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Support images area
        self.support_frame = ttk.LabelFrame(preview_container, text="Support Images")
        self.support_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create a canvas with scrollbar for support images
        self.support_canvas = tk.Canvas(self.support_frame)
        scrollbar = ttk.Scrollbar(self.support_frame, orient=tk.VERTICAL, command=self.support_canvas.yview)
        self.support_canvas.configure(yscrollcommand=scrollbar.set)
        
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.support_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Create a frame inside the canvas to hold images
        self.support_images_frame = ttk.Frame(self.support_canvas)
        self.support_canvas.create_window((0, 0), window=self.support_images_frame, anchor=tk.NW)
        self.support_images_frame.bind("<Configure>", lambda e: self.support_canvas.configure(scrollregion=self.support_canvas.bbox("all")))
        
        # Query image area
        self.query_frame = ttk.LabelFrame(preview_container, text="Query Image")
        self.query_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create a label for query image
        self.query_label = ttk.Label(self.query_frame)
        self.query_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
    def initialize_model(self):
        try:
            input_dim = int(self.input_dim_var.get())
            embedding_dim = int(self.embedding_dim_var.get())
            
            self.model = FewShotLearner(input_dim, embedding_dim)
            self.status_var.set("Model initialized successfully")
            messagebox.showinfo("Success", "Model initialized successfully!")
            
        except Exception as e:
            self.status_var.set(f"Error initializing model: {str(e)}")
            messagebox.showerror("Error", f"Failed to initialize model: {str(e)}")
    
    def load_data(self):
        try:
            # Create synthetic data with explicit dimensions
            input_dim = int(self.input_dim_var.get())
            self.data = torch.randn(1000, input_dim)
            
            self.status_var.set("Synthetic data loaded successfully")
            messagebox.showinfo("Success", "Synthetic data loaded successfully!")
            
        except Exception as e:
            self.status_var.set(f"Error loading data: {str(e)}")
            messagebox.showerror("Error", f"Failed to load data: {str(e)}")
            self.data = None

    
    def load_support_images(self):
        try:
            folder_path = filedialog.askdirectory(title="Select Support Images Folder")
            if not folder_path:
                return
            
            input_dim = int(self.input_dim_var.get())
            # Calculate image size based on input dimension (assuming square images)
            img_size = int(np.sqrt(input_dim))
            self.image_size = (img_size, img_size)
            
            self.support_images, self.support_image_paths = load_image_folder(folder_path, self.image_size)
            
            if self.support_images is not None:
                self.support_count_var.set(f"{len(self.support_image_paths)} images loaded")
                self.status_var.set("Support images loaded successfully")
                self.update_image_preview()
            else:
                self.support_count_var.set("No valid images found")
                messagebox.showwarning("Warning", "No valid images found in the selected folder.")
                
        except Exception as e:
            self.status_var.set(f"Error loading support images: {str(e)}")
            messagebox.showerror("Error", f"Failed to load support images: {str(e)}")
    
    def load_query_image(self):
        try:
            file_path = filedialog.askopenfilename(
                title="Select Query Image",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
            )
            if not file_path:
                return
            
            input_dim = int(self.input_dim_var.get())
            # Calculate image size based on input dimension (assuming square images)
            img_size = int(np.sqrt(input_dim))
            self.image_size = (img_size, img_size)
            
            self.query_image = preprocess_image(file_path, self.image_size)
            self.query_image_path = file_path
            
            if self.query_image is not None:
                self.query_status_var.set("Image loaded")
                self.status_var.set("Query image loaded successfully")
                self.update_image_preview()
            else:
                self.query_status_var.set("Failed to load image")
                messagebox.showwarning("Warning", "Failed to load the selected image.")
                
        except Exception as e:
            self.status_var.set(f"Error loading query image: {str(e)}")
            messagebox.showerror("Error", f"Failed to load query image: {str(e)}")
    
    def update_image_preview(self):
        # Clear existing previews
        for widget in self.support_images_frame.winfo_children():
            widget.destroy()
        
        # Update support images preview
        if self.support_image_paths:
            for i, path in enumerate(self.support_image_paths[:10]):  # Show up to 10 images
                try:
                    img = Image.open(path)
                    img = img.resize((100, 100))  # Thumbnail size
                    photo = ImageTk.PhotoImage(img)
                    
                    # Keep a reference to prevent garbage collection
                    label = ttk.Label(self.support_images_frame, image=photo, text=f"Image {i+1}")
                    label.image = photo
                    label.grid(row=i//3, column=i%3, padx=5, pady=5, sticky=tk.W)
                except Exception as e:
                    print(f"Error displaying image {path}: {str(e)}")
        
        # Update query image preview
        if self.query_image_path:
            try:
                img = Image.open(self.query_image_path)
                img = img.resize((200, 200))  # Larger preview
                photo = ImageTk.PhotoImage(img)
                
                self.query_label.configure(image=photo)
                self.query_label.image = photo
            except Exception as e:
                print(f"Error displaying query image: {str(e)}")
    
    def train_model(self):
        if self.model is None:
            messagebox.showerror("Error", "Please initialize the model first!")
            return
        
        try:
            # Ensure data is initialized
            if self.data is None or len(self.data) == 0:
                # Attempt to load synthetic data if not already done
                self.load_data()
            
            # Double-check data
            if self.data is None or len(self.data) == 0:
                messagebox.showerror("Error", "No training data available. Please load data first.")
                return
            
            num_episodes = int(self.episodes_var.get())
            num_epochs = int(self.epochs_var.get())
            k_shot = int(self.k_shot_var.get())
            
            # Print detailed debug information
            print(f"Training Parameters:")
            print(f"Num Episodes: {num_episodes}")
            print(f"Num Epochs: {num_epochs}")
            print(f"K-Shot: {k_shot}")
            print(f"Data shape: {self.data.shape}")
            
            # Create episodes with verbose error handling
            try:
                train_episodes = create_episodes(self.data, num_episodes, k_shot=k_shot)
                test_episodes = create_episodes(self.data, num_episodes//10, k_shot=k_shot)
                
                # Detailed episode validation
                print(f"Number of training episodes: {len(train_episodes)}")
                print(f"Number of test episodes: {len(test_episodes)}")
                
                # Print first episode details
                if train_episodes:
                    first_support, first_query = train_episodes[0]
                    print(f"First support set shape: {first_support.shape}")
                    print(f"First query set shape: {first_query.shape}")
            except Exception as episode_error:
                print(f"Episode creation error: {episode_error}")
                messagebox.showerror("Error", f"Failed to create training episodes: {str(episode_error)}")
                return
            
            # Validate episodes
            if not train_episodes or not test_episodes:
                messagebox.showerror("Error", "Failed to generate training episodes.")
                return
            
            # Training process with progress tracking
            self.status_var.set("Training in progress...")
            self.root.update()
            
            # Reset training history
            self.training_history = {
                'train_loss': [], 
                'zero_shot_acc': [], 
                'one_shot_acc': [], 
                'few_shot_acc': []
            }
            
            for epoch in range(num_epochs):
                # Update progress bar
                self.progress_var.set((epoch + 1) / num_epochs * 100)
                self.root.update()
                
                # Training
                train_losses = []
                for support_set, query_set in train_episodes:
                    # Ensure tensors are float
                    support_set = support_set.float()
                    query_set = query_set.float()
                    
                    # Debugging: print tensor shapes before training
                    print(f"Epoch {epoch+1} - Support set shape: {support_set.shape}")
                    print(f"Epoch {epoch+1} - Query set shape: {query_set.shape}")
                    
                    # Generate labels
                    labels = torch.randint(0, 2, (query_set.size(0), 1), dtype=torch.float32)
                    
                    # Debugging: print label shape
                    print(f"Epoch {epoch+1} - Labels shape: {labels.shape}")
                    
                    try:
                        loss = self.model.train_episode(support_set, query_set, labels)
                        train_losses.append(loss)
                    except Exception as train_error:
                        print(f"Training episode error: {train_error}")
                        messagebox.showerror("Error", f"Training failed: {str(train_error)}")
                        return
                
                # Evaluation
                try:
                    zero_shot_acc = evaluate_zero_shot(self.model, test_episodes)
                    one_shot_acc = evaluate_one_shot(self.model, test_episodes)
                    few_shot_acc = evaluate_few_shot(self.model, test_episodes, k_shot=k_shot)
                except Exception as eval_error:
                    print(f"Evaluation error: {eval_error}")
                    messagebox.showerror("Error", f"Evaluation failed: {str(eval_error)}")
                    return
                
                # Update history
                self.training_history['train_loss'].append(np.mean(train_losses))
                self.training_history['zero_shot_acc'].append(zero_shot_acc)
                self.training_history['one_shot_acc'].append(one_shot_acc)
                self.training_history['few_shot_acc'].append(few_shot_acc)
                
                # Update plots every 5 epochs
                if (epoch + 1) % 5 == 0:
                    self.update_training_plots()
                    self.update_results_plots()
                    self.root.update()
            
            self.status_var.set("Training completed successfully")
            messagebox.showinfo("Success", "Training completed successfully!")
            
        except Exception as e:
            print(f"Unexpected error: {e}")
            self.status_var.set(f"Error during training: {str(e)}")
            messagebox.showerror("Error", f"Training failed: {str(e)}")


    
    def run_zero_shot(self):
        if self.model is None:
            messagebox.showerror("Error", "Please initialize and train the model first!")
            return
            
        try:
            # Create test episodes
            test_episodes = create_episodes(self.data, 100, k_shot=1)
            
            # Run zero-shot evaluation
            self.status_var.set("Running zero-shot evaluation...")
            self.root.update()
            
            accuracy = evaluate_zero_shot(self.model, test_episodes)
            
            # Update results
            result_text = f"Zero-shot accuracy: {accuracy:.4f}"
            self.status_var.set(result_text)
            messagebox.showinfo("Zero-Shot Results", result_text)
            
        except Exception as e:
            self.status_var.set(f"Error during zero-shot evaluation: {str(e)}")
            messagebox.showerror("Error", f"Zero-shot evaluation failed: {str(e)}")
    
    def run_one_shot(self):
        if self.model is None:
            messagebox.showerror("Error", "Please initialize and train the model first!")
            return
            
        try:
            # Create test episodes
            test_episodes = create_episodes(self.data, 100, k_shot=1)
            
            # Run one-shot evaluation
            self.status_var.set("Running one-shot evaluation...")
            self.root.update()
            
            accuracy = evaluate_one_shot(self.model, test_episodes)
            
            # Update results
            result_text = f"One-shot accuracy: {accuracy:.4f}"
            self.status_var.set(result_text)
            messagebox.showinfo("One-Shot Results", result_text)
            
        except Exception as e:
            self.status_var.set(f"Error during one-shot evaluation: {str(e)}")
            messagebox.showerror("Error", f"One-shot evaluation failed: {str(e)}")
        
    def run_few_shot(self):
        if self.model is None:
            messagebox.showerror("Error", "Please initialize and train the model first!")
            return
            
        try:
            # Get k-shot value
            k_shot = int(self.k_shot_var.get())
            
            # Create test episodes
            test_episodes = create_episodes(self.data, 100, k_shot=k_shot)
            
            # Run few-shot evaluation
            self.status_var.set(f"Running {k_shot}-shot evaluation...")
            self.root.update()
            
            accuracy = evaluate_few_shot(self.model, test_episodes, k_shot=k_shot)
            
            # Update results
            result_text = f"{k_shot}-shot accuracy: {accuracy:.4f}"
            self.status_var.set(result_text)
            messagebox.showinfo(f"{k_shot}-Shot Results", result_text)
            
        except Exception as e:
            self.status_var.set(f"Error during {k_shot}-shot evaluation: {str(e)}")
            messagebox.showerror("Error", f"{k_shot}-shot evaluation failed: {str(e)}")

    def test_with_images(self):
        if self.model is None:
            messagebox.showerror("Error", "Please initialize the model first!")
            return
            
        if self.support_images is None:
            messagebox.showerror("Error", "Please load support images first!")
            return
            
        if self.query_image is None:
            messagebox.showerror("Error", "Please load a query image first!")
            return
        
        try:
            # Get k-shot value
            k_shot = int(self.k_shot_var.get())
            
            # Ensure we have enough support images
            if len(self.support_images) < k_shot:
                messagebox.showerror("Error", f"Not enough support images. Need at least {k_shot} images.")
                return
                
            # Use only k_shot support images
            support_set = self.support_images[:k_shot]
            
            # Run model prediction
            self.status_var.set("Running prediction on images...")
            self.root.update()
            
            # Prepare query image
            query_set = self.query_image.unsqueeze(0)  # Add batch dimension
            
            # Run model based on shot type
            if k_shot == 0:
                # Zero-shot
                prediction = self.model.evaluate(query_set, zero_shot=True)
                shot_type = "Zero-shot"
            elif k_shot == 1:
                # One-shot
                prediction = self.model.evaluate(query_set, support_set)
                shot_type = "One-shot"
            else:
                # Few-shot
                prediction = self.model.evaluate(query_set, support_set)
                shot_type = f"{k_shot}-shot"
                
            # Format prediction
            prediction_value = prediction.item()
            result_text = f"{shot_type} prediction: {prediction_value:.4f}\n"
            result_text += f"Binary prediction: {'Positive' if prediction_value > 0.5 else 'Negative'}"
            
            # Update display
            self.update_results_plots(prediction_value)
            self.status_var.set(f"{shot_type} prediction complete")
            messagebox.showinfo("Prediction Results", result_text)
            
        except Exception as e:
            self.status_var.set(f"Error during image prediction: {str(e)}")
            messagebox.showerror("Error", f"Image prediction failed: {str(e)}")

    def update_training_plots(self):
        # Clear previous plots
        self.loss_plot.clear()
        self.acc_plot.clear()
        
        # Plot training loss
        epochs = range(1, len(self.training_history['train_loss']) + 1)
        self.loss_plot.plot(epochs, self.training_history['train_loss'], 'b-', label='Training Loss')
        self.loss_plot.set_title('Training Loss')
        self.loss_plot.set_xlabel('Epoch')
        self.loss_plot.set_ylabel('Loss')
        self.loss_plot.legend()
        
        # Plot accuracies
        self.acc_plot.plot(epochs, self.training_history['zero_shot_acc'], 'r-', label='Zero-Shot')
        self.acc_plot.plot(epochs, self.training_history['one_shot_acc'], 'g-', label='One-Shot')
        self.acc_plot.plot(epochs, self.training_history['few_shot_acc'], 'y-', label='Few-Shot')
        self.acc_plot.set_title('Evaluation Accuracy')
        self.acc_plot.set_xlabel('Epoch')
        self.acc_plot.set_ylabel('Accuracy')
        self.acc_plot.legend()
        
        self.training_fig.tight_layout()
        self.training_canvas.draw()

    def update_results_plots(self, prediction=None):
        # Clear previous plot
        self.results_plot.clear()
        
        # Create bar chart showing final performance
        shot_types = ['Zero-Shot', 'One-Shot', 'Few-Shot']
        
        if self.training_history['zero_shot_acc'] and self.training_history['one_shot_acc'] and self.training_history['few_shot_acc']:
            accuracies = [
                self.training_history['zero_shot_acc'][-1],
                self.training_history['one_shot_acc'][-1],
                self.training_history['few_shot_acc'][-1]
            ]
            
            # Create bar plot
            bars = self.results_plot.bar(shot_types, accuracies, color=['red', 'green', 'blue'])
            
            # Add prediction marker if provided
            if prediction is not None:
                self.results_plot.axhline(y=prediction, color='black', linestyle='--', label='Current Prediction')
                self.results_plot.legend()
                
            # Add labels
            for bar in bars:
                height = bar.get_height()
                self.results_plot.text(
                    bar.get_x() + bar.get_width()/2., 
                    height + 0.01,
                    f'{height:.4f}',
                    ha='center', 
                    va='bottom'
                )
            
            self.results_plot.set_ylim(0, 1.1)
            self.results_plot.set_title('Model Performance')
            self.results_plot.set_ylabel('Accuracy / Prediction')
            
        else:
            # If no training data available yet
            self.results_plot.text(0.5, 0.5, 'No training data available yet', 
                                ha='center', va='center', transform=self.results_plot.transAxes)
        
        self.results_fig.tight_layout()
        self.results_canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = FewShotLearningGUI(root)
    root.mainloop()
