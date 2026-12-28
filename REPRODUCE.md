# Linux 复现实验

基础代码为 mathemory/AdaptivePhoto 的 0fffe2dda9f57ceac6cca9296379ceeb511949ef。请在独立空目录解压源码，确认 GPU 0 可用。以下命令假设 Miniconda 位于 ~/miniconda3。使用 Bash，项目路径不含空格。

```bash
mkdir -p logs
~/miniconda3/bin/conda create -y -p "$PWD/.envs/adaptivephoto" python=3.11 pip
export PATH="$PWD/.envs/adaptivephoto/bin:$PATH"
python -m pip install -r requirements_server.txt
python prepare.py
nohup bash run_server.sh >logs/runner.log 2>&1 </dev/null &
wait $!
cat logs/check.log
python -u analyze_results.py >logs/analysis.log
```

也可以用 environment.yml 创建同路径环境，替代 conda create 与 pip install 两步。run_server.sh 会重新导出环境清单，依次检查依赖、数据、训练集小样本、正式训练和本机接口。已有 full 或 full.partial 时脚本退出，避免覆盖。检查 logs/status.log 中退出码和 logs/check.log 的 PASS 后再分析。使用 GPU 和多线程计算时，相同种子也可能有数值差异。计时受负载影响。

只做推理时，从结果包取出 full 放到源码根目录，激活环境执行 python app.py。仅加载可信来源的模型。quick 预训练产物与原始数据均不随源码分发。图中 ET、DT、RF 分别代表 Extra Trees、决策树和随机森林。图 01–05、10、11 为共用图，其余按 test 与 holdout 分目录。
