## 目前实现的功能
1. 训练三阶段
```shell
# 通过更改config，现在可以支持tinyllava这种小模型来实现训练
bash adzoo/orion/train_custom.sh
```

2. 在b2d的测试集上测试开环指标
```shell
bash adzoo/orion/orion_dist_eval.sh adzoo/orion/configs/orion_stage3_infer.py ckpts/Orion.pth 1
```

3. 在单个场景或者指定的一些场景上测试得到自定义格式的模型预测结果
```shell
# 这一步需要先生成自定义格式的gt结果(自定义格式查看adzoo/orion/analysis_tools/b2d_vis_format.md)
# 这一个脚本里直接就包含了gt的可视化，可以注释掉
# 运行之前需要cp .env 并修改好路径
cp adzoo/orion/analysis_tools/.env.example adzoo/orion/analysis_tools/.env
python adzoo/orion/analysis_tools/generate_vis_gt_infos_pipeline.py

# 上一步在output/format_data/v1下生成的b2d_infos_val.pkl可以作为test_custom配置文件中的数据集输入模型进行推理
bash adzoo/orion/test_custom.sh

# 这一步完成以后在output/format_data/v1/的场景名下会有results/results.pkl，可视化可以把这个和gt一起传入vis脚本，用gt主要是来利用gt的地图; 就可以生成可视化图片和视频了
# visualization_custom只能分开可视化gt或者pred（提供result.pkl），可视化时提供gt是为了画地图
# visualization_pred_on_gt只需要提供一个gt.pkl，pred作为键值放在里边，可以同时画出gt_trajs和pred_trajs
python adzoo/orion/analysis_tools/visualization_custom.py --result_path results.pkl --data_info_vis_path xx/b2d_infos_val_vis_format_w_id.pkl --big_map_info_path data/bench2drive_full/infos/b2d_map_infos.pkl --save_path xx/visualization_pred --vis_mode pred
```

4. tools下还有一些llm,vlm的测试脚本，支持手动导入和加载模型权重而不依赖于transformers的自动化组件


## 后续可以挖掘的功能

1. 添加更多的llm支持，例如qwen2,qwen3系列

2. fsdp或者deepspeed（deepspeed需要接管训练流程，在mmcv的框架下可能难度较大）来对模型进行分片，以实现更高效的训练。fsdp之前已经尝试过，并且集成在了代码当中，当时受限于llama-7B显存不够用fp16的一些错误，现在有了tinyllava很有可能已经work，但是没有时间去测试了，后续有时间再测试下。
最新：已经测试过了还是会有问题，主要是激活checkpoint会和现有自定义的一些函数存在冲突，正常使用FSDP+checkpoint需要所有的函数里不出现inplace操作，这一点目前orion还没做到，很多都会报inplace错误和维度错误，猜测就是函数前传没有处理好。单独用transformers里的模型都是没问题的，现在就是自定义的这些head和detector现在还用不了fsdp+checkpoint。模型不是特别大，卡比较少的时候单独用fsdp的显存节省也很有限，还不如单独用checkpoint；所以这个先搁置了。

3. 在bench2drive上的闭环评测，由于需要的时间太久，一直还没测过，有空可以测测看。
