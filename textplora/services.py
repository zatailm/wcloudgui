"""Helpers for threads, caches, buttons, warnings and lazy imports"""

import psutil
from PySide6.QtCore import QMutex, QObject, QRecursiveMutex, QThread, Signal
from .core import logger


class LazyLoader:
    """
    Optimized lazy loading system for managing heavy dependencies.
    
    This class implements a singleton pattern with caching to ensure
    efficient loading and reuse of module imports. It helps reduce
    memory usage and startup time by loading modules only when needed.
    
    Attributes:
        _instances (dict): Singleton instances storage
        _cache (dict): Module cache storage
        
    Methods:
        load(module_name, class_name=None): 
            Lazily loads a module or class and caches it
            
    Example:
        >>> loader = LazyLoader()
        >>> TextBlob = loader.load('textblob', 'TextBlob')
        >>> vader = loader.load('vaderSentiment.vaderSentiment')
    """
    _instances = {}
    _cache = {}
    
    @classmethod
    def load(cls, module_name: str, class_name: str = None) -> object:
        """
        Lazily load and cache a module or specific class.
        
        Args:
            module_name (str): Name of the module to import
            class_name (str, optional): Specific class to import from module
            
        Returns:
            object: Loaded module or class
            
        Raises:
            ImportError: If module/class cannot be loaded
        """
        key = f"{module_name}.{class_name}" if class_name else module_name
        if key not in cls._cache:
            try:
                module = __import__(module_name, fromlist=[class_name] if class_name else [])
                cls._cache[key] = getattr(module, class_name) if class_name else module
            except ImportError as e:
                logger.error(f"Failed to load {key}: {e}")
                return None
        return cls._cache[key]

class ResourceManager:
    """Resource management with caching"""
    def __init__(self):
        self._resources = {}
        self._mutex = QMutex()
        
    def get(self, resource_id, creator_func):
        self._mutex.lock()
        try:
            if resource_id not in self._resources:
                self._resources[resource_id] = creator_func()
            return self._resources[resource_id]
        finally:
            self._mutex.unlock()
            
    def cleanup(self):
        self._mutex.lock()
        try:
            for resource in self._resources.values():
                if hasattr(resource, 'cleanup'):
                    resource.cleanup()
            self._resources.clear()
        finally:
            self._mutex.unlock()

class ThreadManager:
    def __init__(self):
        self.active_threads = []
        self.mutex = QRecursiveMutex()
        
    def add_thread(self, thread):
        """Menambahkan thread ke daftar thread aktif"""
        self.mutex.lock()
        try:
            if not isinstance(thread, QThread):
                raise TypeError("Thread harus merupakan instance dari QThread")
                
            thread.finished.connect(lambda: self.remove_thread(thread))
            self.active_threads.append(thread)
        finally:
            self.mutex.unlock()
            
    def remove_thread(self, thread):
        """Menghapus thread dari daftar thread aktif"""
        self.mutex.lock()
        try:
            if thread in self.active_threads:
                self.active_threads.remove(thread)
        finally:
            self.mutex.unlock()
            
    def cleanup_finished(self):
        """Membersihkan thread yang sudah selesai dari daftar"""
        self.mutex.lock()
        try:
            # Salin list untuk menghindari modifikasi saat iterasi
            for thread in self.active_threads[:]:
                if not thread.isRunning() or thread.isFinished():
                    self.remove_thread(thread)
        finally:
            self.mutex.unlock()
            
    def stop_all_threads(self, wait_timeout=1000):
        """Menghentikan semua thread yang aktif"""
        self.mutex.lock()
        try:
            for thread in self.active_threads[:]:  # Copy list untuk iterasi yang aman
                if thread.isRunning():
                    thread.requestInterruption()
                    thread.quit()
                    if not thread.wait(wait_timeout):
                        logger.warning(f"Thread {thread.objectName() or 'unnamed'} tidak merespons, memaksa berhenti")
                        thread.terminate()
                self.remove_thread(thread)
                try:
                    thread.deleteLater()
                except:
                    pass
        finally:
            self.mutex.unlock()

class WarningEmitter(QObject):
    token_warning = Signal(str)

class CustomWarningHandler:
    def __init__(self, emitter):
        self.emitter = emitter
        self.reported_tokens = set()

    def handle_warning(self, message, category, filename, lineno, file=None, line=None):
        if "Your stop_words may be inconsistent" in str(message):
            tokens = self._extract_tokens(str(message))
            if tokens:
                self.emitter.token_warning.emit(", ".join(tokens))
                self.reported_tokens.update(tokens)

    def _extract_tokens(self, message):
        start = message.find('[') + 1
        end = message.find(']')
        if start > 0 and end > start:
            return [token.strip("'") for token in message[start:end].split(', ')]
        return []

class PerformanceMonitor:
    """Monitor system resources and performance"""
    
    @staticmethod
    def check_resources():
        """Check available system resources"""
        try:
            mem = psutil.virtual_memory()
            mem_available = mem.available / 1024 / 1024
            cpu_available = 100 - psutil.cpu_percent()
            return mem_available, cpu_available
        except Exception as e:
            logger.error(f"Resource check error: {e}")
            return 1000, 50

class ButtonStateManager:
    """Manages button states during processing operations"""
    def __init__(self, main_window):
        self.main_window = main_window
        self.button_states = {}
        self.process_buttons = [
            'generate_wordcloud_button',
            'sentiment_button',
            'analyze_topics_btn',
            'extract_keywords_btn',
            'text_stats_button',
            'save_wc_button',
            'summarize_button',
            'load_file_button',
        ]
        
    def save_states(self):
        """Save current state of all process buttons"""
        for btn_name in self.process_buttons:
            if hasattr(self.main_window, btn_name):
                btn = getattr(self.main_window, btn_name)
                self.button_states[btn_name] = btn.isEnabled()
            elif hasattr(self.main_window.topic_tab, btn_name):
                btn = getattr(self.main_window.topic_tab, btn_name)
                self.button_states[btn_name] = btn.isEnabled()
                
    def disable_other_buttons(self, active_button):
        """Disable all process buttons except the active one"""
        self.save_states()
        for btn_name in self.process_buttons:
            if btn_name != active_button:
                if hasattr(self.main_window, btn_name):
                    getattr(self.main_window, btn_name).setEnabled(False)
                elif hasattr(self.main_window.topic_tab, btn_name):
                    getattr(self.main_window.topic_tab, btn_name).setEnabled(False)
                    
    def restore_states(self):
        """Restore buttons to their previous states"""
        for btn_name, was_enabled in self.button_states.items():
            if hasattr(self.main_window, btn_name):
                getattr(self.main_window, btn_name).setEnabled(was_enabled)
            elif hasattr(self.main_window.topic_tab, btn_name):
                getattr(self.main_window.topic_tab, btn_name).setEnabled(was_enabled)
        self.button_states.clear()

class CacheManager:
    """Registers cached functions so that Clear Cache can empty them"""
    
    def __init__(self):
        self.cached_functions = []
        
    def register_cached_function(self, func):
        """
        Mendaftarkan fungsi yang menggunakan cache
        
        Args:
            func: Fungsi dengan dekorator lru_cache
        """
        if hasattr(func, 'cache_clear'):
            self.cached_functions.append(func)
            logger.debug(f"Registered cached function: {func.__name__}")
        else:
            logger.warning(f"Function {func.__name__} has no cache_clear method")
    
    def register_cached_property(self, instance, property_name):
        """
        Mendaftarkan cached_property
        
        Args:
            instance: Instance objek yang memiliki cached_property
            property_name: Nama property yang di-cache
        """
        if hasattr(instance.__class__, property_name):
            # Simpan referensi ke instance dan nama property
            self.cached_functions.append((instance, property_name))
            logger.debug(f"Registered cached property: {property_name}")
        else:
            logger.warning(f"Property {property_name} is not found in class")
    
    def clear_all_caches(self):
        """Membersihkan semua cache yang terdaftar"""
        cleared_count = 0
        
        for item in self.cached_functions:
            try:
                if isinstance(item, tuple):
                    # Ini adalah cached_property
                    instance, prop_name = item
                    # Reset atribut cache untuk memaksa recalculation
                    if hasattr(instance, f"_{prop_name}"):
                        delattr(instance, f"_{prop_name}")
                        cleared_count += 1
                else:
                    # Ini adalah fungsi dengan lru_cache
                    item.cache_clear()
                    cleared_count += 1
            except Exception as e:
                logger.error(f"Error clearing cache: {e}")
        
        # Juga bersihkan cache LazyLoader
        if hasattr(LazyLoader, '_cache'):
            LazyLoader._cache.clear()
            cleared_count += 1
            
        logger.info(f"Cleared {cleared_count} caches due to high memory usage")
