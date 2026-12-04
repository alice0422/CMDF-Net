CMDF-Net 双模态异常行为识别演示系统
=====================================

一键启动 (Windows)：
  双击 run.bat
  首次启动会优先使用绑定的现有 Python 环境，并按需安装依赖（5-10 分钟）
  之后启动只需要 5-10 秒
  浏览器打开 http://localhost:7860

当前脚本已优先绑定到你的现有环境：
  E:\Codes\edgeyolo-main\edgeyolo\python.exe
  直接运行 run.bat 即可，缺少依赖时会安装到这个环境里

如果上面的 Python 路径不存在：
  脚本会继续尝试复用当前已激活的 conda / venv 环境
  还不行时才会回退到本目录下的 .venv

如果你的电脑没有 NVIDIA GPU：
  双击 run_cpu.bat（强制使用 CPU，推理慢约 20 秒/段，但可用）

如果想用 GPU（需要 NVIDIA 显卡 + CUDA 驱动）：
  可在当前脚本绑定的 Python 环境中手动升级 PyTorch 到 CUDA 版本：
    E:\Codes\edgeyolo-main\edgeyolo\python.exe -m pip uninstall -y torch
    E:\Codes\edgeyolo-main\edgeyolo\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu121

----------------------------------------------------------------

目录结构：
  run.bat                              # Windows 一键启动脚本（默认 GPU，无 GPU 自动 CPU）
  run_cpu.bat                          # Windows 强制 CPU 启动脚本
  demo.py                              # 演示系统主程序
  README.txt                           # 本文件
  requirements.txt                     # Python 依赖
  models/                              # 模型代码
    cmdf_net.py                        # CMDF-Net 主模型
  data/
    mihab_dataset.py                   # 类别名等常量
  configs/cmdf/cmdf_final.yaml         # CMDF-Net 配置
  checkpoints/cmdf/cmdf_final/
    best_model.pth                     # 训练好的权重 (epoch 6, Top-1 87.41%)
  pretrained/pytorch-i3d/
    pytorch_i3d.py                     # I3D 架构定义（无需 .pt 权重，ckpt 已包含）
  samples/Fighting_sample/             # 一对示例视频
    registered_visible.avi
    resized_thermal.avi

----------------------------------------------------------------

手动运行（不用 bat 脚本）：

GPU：  E:\Codes\edgeyolo-main\edgeyolo\python.exe demo.py --gpu 0
CPU：  E:\Codes\edgeyolo-main\edgeyolo\python.exe demo.py --gpu ""

参数：
  --config       配置路径，默认 configs/cmdf/cmdf_final.yaml
  --checkpoint   权重路径，默认 checkpoints/cmdf/cmdf_final/best_model.pth
  --gpu          GPU id，默认 0，传 "" 走 CPU
  --port         Gradio 端口，默认 7860
  --share        创建公网链接

----------------------------------------------------------------

使用流程：
  1. 启动后访问 http://localhost:7860
  2. 上传一对同步采集的可见光视频和红外视频
     或在最下方"示例视频"区点击 samples/Fighting_sample 一键加载
  3. 点击"开始识别"，1-3 秒（GPU）或 20 秒左右（CPU）得到 6 类概率分布

----------------------------------------------------------------

模型信息：
  网络名称       CMDF-Net (Cross-Modal Dynamic Fusion Network)
  骨干           Shared I3D (Kinetics-400 pretrained)
  融合模块       CMFI = CCM + CSA + AGF
  输入           可见光 (1, 3, 30, 224, 224) + 红外 (1, 3, 30, 224, 224)
  输出           6 类 logits → softmax 概率
  参数量         12.74M
  测试 Top-1     87.41%

类别：
  Running, Fighting, Biking, Object_Carrying, Object_Unattended, Normal

----------------------------------------------------------------

可能遇到的问题：

Q: run.bat 双击后秒退？
A: 大概率没装 Python。先到 https://www.python.org/downloads/ 装 Python 3.10+，
   安装时一定要勾选 "Add Python to PATH"，重启电脑后再双击 run.bat。

Q: 安装依赖时网速慢？
A: 在当前使用的 Python 环境里手动跑：
   E:\Codes\edgeyolo-main\edgeyolo\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

Q: 启动后浏览器打不开 localhost:7860？
A: 等 console 出现 "Running on local URL: http://0.0.0.0:7860" 再打开浏览器。
   防火墙弹窗时记得允许 Python 网络访问。

Q: 上传视频后识别报错 "视频读取失败"？
A: 视频编码不被 OpenCV 支持。换 .avi 或 .mp4 (H.264/MJPEG 编码) 即可。
   示例视频 samples/Fighting_sample/ 是测试过可用的格式。

Q: GPU 模式启动时报 CUDA 相关错？
A: 用 run_cpu.bat 强制走 CPU 模式即可，演示不受影响。
