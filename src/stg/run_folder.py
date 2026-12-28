"""A temporary folder for a model that trains in a subprocess and exchanges files with it."""
import os
import shutil
import tempfile
import weakref


class RunFolderMixin:
    """Give each training its own folder, so runs do not share files and the package can be read-only.

    The folder is in the system folder for temporary files (set TMPDIR to change it). It
    stays until ``cleanup()``, because sampling reads the trained model from it.
    """

    _run_dir = None
    _cleaned_up = False

    def _new_run_dir(self):
        """Delete the folder of an earlier training, and make a new one."""
        self.cleanup()
        self._run_dir = tempfile.mkdtemp(prefix=f"stg_{type(self).__name__}_")
        self._cleaned_up = False
        # Also delete it if the model is garbage-collected or Python exits.
        weakref.finalize(self, shutil.rmtree, self._run_dir, ignore_errors=True)
        return self._run_dir

    def _in_run_dir(self, *parts):
        return os.path.join(self._run_dir, *parts)

    def cleanup(self):
        """Delete the files of the training. Then the model cannot sample. Safe to call again."""
        if self._run_dir:
            shutil.rmtree(self._run_dir, ignore_errors=True)
        self._run_dir = None
        self._cleaned_up = True
        self.trained = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False
