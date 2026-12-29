"""Python踩坑助手主程序：运行此文件后在控制台输入问题。"""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).with_name("02_问答助手_填空.py")), run_name="__main__")
