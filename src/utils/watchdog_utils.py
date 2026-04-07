"""
文件监控工具模块

提供基于 watchdog 的文件系统监控功能，可用于：
- 监控特定文件的创建事件
- 自动执行命令响应文件变化
- 支持自定义监控路径和目标文件名
"""

import time
import subprocess
from typing import Optional, Callable

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    HAS_WATCHDOG = True
except ImportError:
    HAS_WATCHDOG = False
    Observer = None
    FileSystemEventHandler = object


class FileWatcherHandler(FileSystemEventHandler):
    """
    文件监控事件处理器。
    
    当监控目录中出现目标文件时，执行指定的回调函数或命令。
    """
    
    def __init__(
        self,
        target_filename: str,
        callback: Optional[Callable[[str], None]] = None,
        command: Optional[str] = None
    ):
        """
        初始化文件监控处理器。
        
        Args:
            target_filename: 要监控的目标文件名
            callback: 文件创建时的回调函数，接收文件路径作为参数
            command: 要执行的命令（当 callback 为 None 时使用）
        """
        self.target_filename = target_filename
        self.callback = callback
        self.command = command
    
    def on_created(self, event):
        """处理文件创建事件。"""
        if event.src_path.endswith(self.target_filename):
            print(f"检测到文件: {event.src_path}")
            
            if self.callback:
                self.callback(event.src_path)
            elif self.command:
                print(f"执行命令: {self.command}")
                subprocess.run(self.command, shell=True)


def watch_folder(
    folder_path: str,
    target_filename: str,
    callback: Optional[Callable[[str], None]] = None,
    command: Optional[str] = None,
    recursive: bool = False
) -> None:
    """
    监控指定文件夹，当目标文件被创建时执行回调或命令。
    
    按 Ctrl+C 停止监控。
    
    Args:
        folder_path: 要监控的文件夹路径
        target_filename: 目标文件名（如 'M_mvm.npy'）
        callback: 文件创建时的回调函数，接收文件路径作为参数
        command: 要执行的命令（当 callback 为 None 时使用）
        recursive: 是否递归监控子目录
        
    Raises:
        ImportError: 如果未安装 watchdog 库
        ValueError: 如果 callback 和 command 都未提供
    """
    if not HAS_WATCHDOG:
        raise ImportError(
            "watchdog library is required. "
            "Install it with: pip install watchdog"
        )
    
    if callback is None and command is None:
        raise ValueError("Either callback or command must be provided")
    
    event_handler = FileWatcherHandler(target_filename, callback, command)
    observer = Observer()
    observer.schedule(event_handler, folder_path, recursive=recursive)
    observer.start()
    
    print(f"开始监控文件夹: {folder_path}")
    print(f"目标文件: {target_filename}")
    print("按 Ctrl+C 停止监控")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n停止监控...")
        observer.stop()
    observer.join()


def create_watchdog(
    folder_path: str,
    target_filename: str,
    command: str,
    recursive: bool = False
):
    """
    创建一个文件监控器（非阻塞模式）。
    
    返回的观察者对象需要手动启动和停止。
    
    Args:
        folder_path: 要监控的文件夹路径
        target_filename: 目标文件名
        command: 要执行的命令
        recursive: 是否递归监控子目录
        
    Returns:
        watchdog.observers.Observer: 观察者对象
        
    Raises:
        ImportError: 如果未安装 watchdog 库
    """
    if not HAS_WATCHDOG:
        raise ImportError(
            "watchdog library is required. "
            "Install it with: pip install watchdog"
        )
    
    event_handler = FileWatcherHandler(target_filename, command=command)
    observer = Observer()
    observer.schedule(event_handler, folder_path, recursive=recursive)
    
    return observer


if __name__ == "__main__":
    # 示例：监控 npy 文件夹，当 M_mvm.npy 被创建时执行 main.py
    import os
    from src.config import DatasetConfig
    
    folder_to_watch = os.path.join(DatasetConfig.ROOT_DIR, "npy")
    target_filename = "M_mvm.npy"
    command_to_execute = "python main.py"
    
    watch_folder(
        folder_path=folder_to_watch,
        target_filename=target_filename,
        command=command_to_execute
    )
