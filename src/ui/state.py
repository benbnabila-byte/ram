from ui.helpers.preproc_cache import PreprocessedCache
from ui.helpers.preproc_manager import PreprocessingManager
from ui.helpers.training_cache import TrainingCache
from ui.helpers.training_manager import TrainingManager

training_preproc_manager = PreprocessingManager()
training_preproc_cache = PreprocessedCache(version="1.0")

training_manager = TrainingManager()
training_cache = TrainingCache(version="1.0")

analysis_preproc_manager = PreprocessingManager()
analysis_preproc_cache = PreprocessedCache(version="1.0")
