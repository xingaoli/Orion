from .builder import build_linear_layer, build_transformer
from .weight_init import (INITIALIZERS, Caffe2XavierInit, ConstantInit,
                          KaimingInit, NormalInit, PretrainedInit,
                          TruncNormalInit, UniformInit, XavierInit,
                          bias_init_with_prob, caffe2_xavier_init,
                          constant_init, initialize, kaiming_init, normal_init,
                          trunc_normal_init, uniform_init, xavier_init)
from .fuse_conv_bn import fuse_conv_bn
from .layer_decay_optimizer_constructor import LearningRateDecayOptimizerConstructor

# Re-export from bricks_orion for backward compatibility
from ..bricks_orion import (
    GridMask, NormedConv2d, NormedLinear, Bottleneck,
    ResLayer, SimplifiedBasicBlock, DistributionModule, PredictModel,
    SinePositionalEncoding, LearnedPositionalEncoding, pos2posemb3d,
    CustomTransformerDecoder, CustomTransformerDecoderLayer,
    DiffMotionPlanningRefinementModule, SinusoidalPosEmb,
    gen_sineembed_for_position, linear_relu_ln, py_sigmoid_focal_loss,
    # petr_transformers exports
    MultiheadAttentionWrapper, MultiHeadAttentionwDropout, FFN,
    PETRTransformerDecoderLayer, PETRTransformerDecoder,
    PETRTemporalTransformer, OrionTransformerDecoderLayer,
    OrionTransformerDecoder,
    # attention exports
    FlashAttention, FlashMHA
)
