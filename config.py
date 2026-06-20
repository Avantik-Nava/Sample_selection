import os
from dataclasses import dataclass, field
from typing import List, Tuple, Dict


@dataclass
class PathsConfig:
    """All file and directory paths"""
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    yolox_dir: str = os.path.join(base_dir, "..")
    
    embedding_path: str = os.path.join(yolox_dir, "saved_embeddings", "embeddings.npy")
    image_scores_path: str = os.path.join(yolox_dir, "sample_selection_results", "all_image_scores.csv")
    sample_selection_path: str = os.path.join(yolox_dir, "sample_selection_results", "sample_selection.csv")
    jpeg_images_dir: str = os.path.join(yolox_dir, "datasets", "VOCdevkit", "VOC2012", "JPEGImages")
    classes_path: str = os.path.join(yolox_dir, "datasets", "VOCdevkit", "classes.txt")
    
    output_dir: str = os.path.join(base_dir, "output")
    reports_dir: str = os.path.join(output_dir, "reports")
    plots_dir: str = os.path.join(output_dir, "plots")
    selections_dir: str = os.path.join(output_dir, "selections")


@dataclass
class DataConfig:
    """Data-related configurations"""
    total_samples: int = 51784
    embedding_dim: int = 512
    target_samples: int = 11256
    selection_ratio: float = 0.217  # 11256 / 51784


@dataclass
class DensityConfig:
    """Density-based selection parameters"""
    n_bins: int = 10
    close_percent: float = 0.15
    medium_percent: float = 0.15
    far_percent: float = 0.25
    bandwidth: float = 0.5
    kernel: str = "gaussian"


@dataclass
class UncertaintyConfig:
    """Uncertainty-based selection parameters"""
    methods: List[str] = field(default_factory=lambda: ["entropy", "least_confidence", "margin"])
    temperature: float = 1.0
    top_k_ratio: float = 0.3
    entropy_threshold: float = 0.7
    margin_threshold: float = 0.3


@dataclass
class DiversityConfig:
    """Diversity-based selection parameters"""
    methods: List[str] = field(default_factory=lambda: ["k_center", "max_margin", "facilitated"])
    k_centers: int = 100
    n_init: int = 10
    max_iter: int = 300
    random_seed: int = 42


@dataclass
class StratifiedConfig:
    """Stratified selection parameters"""
    methods: List[str] = field(default_factory=lambda: ["proportional", "balanced", "difficulty_aware"])
    min_samples_per_class: int = 100
    balance_factor: float = 0.5
    difficulty_percentiles: List[float] = field(default_factory=lambda: [25, 50, 75])


@dataclass
class HybridConfig:
    """Hybrid selection parameters"""
    uncertainty_weight: float = 0.35
    diversity_weight: float = 0.30
    density_weight: float = 0.20
    stratified_weight: float = 0.15
    combination_method: str = "weighted_score"


@dataclass
class EnsembleConfig:
    """Ensemble selection parameters - MAIN FOCUS"""
    voting_method: str = "weighted"  # "hard", "soft", "weighted"
    min_votes_threshold: int = 3
    technique_weights: Dict[str, float] = field(default_factory=lambda: {
        "uncertainty": 0.30,
        "diversity": 0.25,
        "density": 0.20,
        "stratified": 0.15,
        "hybrid": 0.10
    })
    rank_fusion_method: str = "reciprocal_rank"  # "reciprocal_rank", "borda_count", "copeland"
    confidence_calibration: bool = True
    n_rounds: int = 5
    elimination_ratio: float = 0.1


@dataclass
class EvaluationConfig:
    """Evaluation parameters"""
    metrics: List[str] = field(default_factory=lambda: [
        "mAP", "precision", "recall", "f1_score",
        "class_coverage", "diversity_score", "representativeness"
    ])
    base_mAP: float = 96.77  # Computed on VOC2012 validation with 8 custom classes
    target_mAP: float = 97.5  # Goal: improve over base
    iou_threshold: float = 0.5
    confidence_threshold: float = 0.5


@dataclass
class VisualizationConfig:
    """Visualization parameters"""
    figure_size: Tuple[int, int] = (14, 8)
    dpi: int = 150
    color_palette: List[str] = field(default_factory=lambda: [
        "#2ecc71", "#e74c3c", "#3498db", "#f39c12",
        "#9b59b6", "#1abc9c", "#e67e22", "#34495e"
    ])
    save_plots: bool = True
    show_plots: bool = False


@dataclass
class SampleSelectionConfig:
    """Master configuration combining all sub-configs"""
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    density: DensityConfig = field(default_factory=DensityConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    diversity: DiversityConfig = field(default_factory=DiversityConfig)
    stratified: StratifiedConfig = field(default_factory=StratifiedConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    
    random_seed: int = 42
    verbose: bool = True
    log_level: str = "INFO"
    
    def __post_init__(self):
        """Create output directories if they don't exist"""
        os.makedirs(self.paths.output_dir, exist_ok=True)
        os.makedirs(self.paths.reports_dir, exist_ok=True)
        os.makedirs(self.paths.plots_dir, exist_ok=True)
        os.makedirs(self.paths.selections_dir, exist_ok=True)


config = SampleSelectionConfig()
