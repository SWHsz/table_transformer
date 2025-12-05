import time
import subprocess
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# 定义文件夹路径和目标文件名
folder_to_watch = "/root/table_transformer/dataset/iscxvpn2016/npy"  # 替换为你要监控的文件夹路径
target_filename = "M_mvm.npy"  # 替换为你要监控的文件名

# 定义要执行的命令
command_to_execute = "python main.py"  # 替换为你要执行的命令

class FileWatcherHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.src_path.endswith(target_filename):  # 检查是否是目标文件
            print(f"检测到文件: {event.src_path}")
            # 执行命令
            subprocess.run(command_to_execute, shell=True)

def watch_folder():
    event_handler = FileWatcherHandler()
    observer = Observer()
    observer.schedule(event_handler, folder_to_watch, recursive=False)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == "__main__":
    watch_folder()