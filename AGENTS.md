# AGENTS.md

这个项目是一个educational但high performance的N-Body重力模拟。要能支持超大规模的多体模拟。
代码简洁易读。
支持多线程CPU和GPU计算。
GPU计算用CUDA实现，对于fp64性能差的硬件用double fp32模拟。
用Rust+cudarc实现计算，模拟数据导出。可视化界面用html实现。