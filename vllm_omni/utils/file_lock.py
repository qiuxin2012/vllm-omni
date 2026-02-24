# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Cross-platform file locking utility for vLLM-Omni.

This module provides a unified file locking interface that works on both
Windows and Unix/Linux systems. It abstracts away the platform-specific
differences between msvcrt (Windows) and fcntl (Unix/Linux).

Usage:
    from vllm_omni.utils.file_lock import FileLock
    
    # Context manager (recommended)
    with FileLock("/path/to/lock.file") as lock:
        # Critical section
        pass
    
    # Manual acquire/release
    lock = FileLock("/path/to/lock.file")
    lock.acquire(exclusive=True)
    try:
        # Critical section
        pass
    finally:
        lock.release()
"""

import os
import platform
import time
from typing import Optional

# Platform-specific imports
if platform.system() == "Windows":
    import msvcrt
else:
    import fcntl


class FileLock:
    """
    Cross-platform file locking utility.
    
    Provides a unified interface for file locking that works on both Windows
    (using msvcrt) and Unix/Linux (using fcntl).
    
    Attributes:
        lock_file_path: Path to the lock file
        lock_file: File handle for the lock file (None when not locked)
        lock_fd: File descriptor for the lock file (used on Windows with os.open)
        is_windows: True if running on Windows
        timeout: Maximum time to wait for lock acquisition (seconds)
    """

    def __init__(self, lock_file_path: str, timeout: float = 30.0):
        """
        Initialize a FileLock.
        
        Args:
            lock_file_path: Path to the lock file
            timeout: Maximum time to wait for lock acquisition in seconds (default: 30.0)
        """
        self.lock_file_path = lock_file_path
        self.lock_file: Optional[object] = None
        self.lock_fd: Optional[int] = None
        self.is_windows = platform.system() == "Windows"
        self.timeout = timeout

    def __enter__(self):
        """Context manager entry - acquire the lock."""
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - release the lock."""
        self.release()

    def acquire(self, exclusive: bool = True, blocking: bool = True) -> bool:
        """
        Acquire file lock.
        
        Args:
            exclusive: If True, acquire exclusive lock; if False, acquire shared lock
                      (Note: Windows msvcrt doesn't support shared locks natively,
                       so shared locks are implemented as exclusive locks on Windows)
            blocking: If True, wait until lock is available; if False, return immediately
                     (Note: blocking mode uses timeout for maximum wait time)
        
        Returns:
            True if lock was acquired, False if non-blocking and lock was not available
            
        Raises:
            OSError: If lock acquisition fails after timeout (in blocking mode)
        """
        start_time = time.time()
        
        # Ensure directory exists
        try:
            os.makedirs(os.path.dirname(self.lock_file_path), exist_ok=True)
        except Exception:
            pass  # Directory might already exist or path might be in root
        
        while True:
            try:
                if self.is_windows:
                    return self._acquire_windows(exclusive, blocking)
                else:
                    return self._acquire_unix(exclusive, blocking)
                    
            except (OSError, BlockingIOError) as e:
                # Lock is held by another process
                if not blocking:
                    return False
                
                # Check timeout
                if time.time() - start_time >= self.timeout:
                    raise OSError(f"Could not acquire file lock after {self.timeout}s timeout") from e
                
                # Clean up failed attempt
                self._cleanup_failed_attempt()
                
                # Wait before retry
                time.sleep(0.1)
                continue

    def _acquire_windows(self, exclusive: bool, blocking: bool) -> bool:
        """Windows-specific lock acquisition using msvcrt."""
        # Open or create the lock file using os.open for better control
        self.lock_fd = os.open(
            self.lock_file_path,
            os.O_CREAT | os.O_RDWR | os.O_TRUNC,
            0o644
        )
        
        # Try to lock the file
        lock_mode = msvcrt.LK_NBLCK if not blocking else msvcrt.LK_LOCK
        
        try:
            msvcrt.locking(self.lock_fd, lock_mode, 1)
            
            # Write PID to lock file for debugging
            pid_data = f"{os.getpid()}\n".encode()
            os.write(self.lock_fd, pid_data)
            os.fsync(self.lock_fd)
            
            return True
            
        except OSError:
            # Lock failed
            if self.lock_fd is not None:
                try:
                    os.close(self.lock_fd)
                except OSError:
                    pass
                self.lock_fd = None
            raise

    def _acquire_unix(self, exclusive: bool, blocking: bool) -> bool:
        """Unix/Linux-specific lock acquisition using fcntl."""
        # Open or create the lock file
        self.lock_fd = os.open(
            self.lock_file_path,
            os.O_CREAT | os.O_RDWR,
            0o644
        )
        
        # Determine lock type
        lock_type = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        if not blocking:
            lock_type |= fcntl.LOCK_NB
        
        try:
            fcntl.flock(self.lock_fd, lock_type)
            
            # Write PID to lock file for debugging
            os.ftruncate(self.lock_fd, 0)  # Clear file
            pid_data = f"{os.getpid()}\n".encode()
            os.write(self.lock_fd, pid_data)
            os.fsync(self.lock_fd)
            
            return True
            
        except BlockingIOError:
            # Lock failed (non-blocking mode)
            if self.lock_fd is not None:
                try:
                    os.close(self.lock_fd)
                except OSError:
                    pass
                self.lock_fd = None
            raise

    def _cleanup_failed_attempt(self):
        """Clean up after a failed lock acquisition attempt."""
        if self.lock_fd is not None:
            try:
                os.close(self.lock_fd)
            except OSError:
                pass
            self.lock_fd = None
        
        if self.lock_file is not None:
            try:
                self.lock_file.close()
            except Exception:
                pass
            self.lock_file = None

    def release(self) -> None:
        """
        Release the file lock.
        
        This method is safe to call multiple times and will not raise
        exceptions if the lock is already released.
        """
        if self.lock_fd is not None:
            try:
                if self.is_windows:
                    # Unlock on Windows
                    msvcrt.locking(self.lock_fd, msvcrt.LK_UNLCK, 1)
                else:
                    # Unlock on Unix/Linux
                    fcntl.flock(self.lock_fd, fcntl.LOCK_UN)
                
                os.close(self.lock_fd)
                
            except (OSError, ValueError):
                # Ignore errors during release
                pass
            finally:
                self.lock_fd = None
        
        if self.lock_file is not None:
            try:
                self.lock_file.close()
            except Exception:
                pass
            finally:
                self.lock_file = None

    def is_locked(self) -> bool:
        """
        Check if this FileLock instance currently holds a lock.
        
        Returns:
            True if lock is held, False otherwise
        """
        return self.lock_fd is not None or self.lock_file is not None


class DeviceInitLock(FileLock):
    """
    Specialized file lock for device initialization.
    
    This is a convenience class that automatically generates lock file paths
    based on device IDs and provides device-specific logging.
    """

    def __init__(self, device_id: int, timeout: float = 30.0):
        """
        Initialize a device initialization lock.
        
        Args:
            device_id: Device ID to lock
            timeout: Maximum time to wait for lock acquisition in seconds
        """
        self.device_id = device_id
        lock_file_path = self._get_lock_file_path(device_id)
        super().__init__(lock_file_path, timeout)

    @staticmethod
    def _get_lock_file_path(device_id: int) -> str:
        """Generate platform-specific lock file path for a device."""
        if platform.system() == "Windows":
            import tempfile
            temp_dir = tempfile.gettempdir()
            return os.path.join(temp_dir, f"vllm_omni_device_{device_id}_init.lock")
        else:
            return f"/tmp/vllm_omni_device_{device_id}_init.lock"
