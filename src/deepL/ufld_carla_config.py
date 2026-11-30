# DATA
dataset = 'Tusimple'
data_root = '/home/mariofb/tfg_carla/tusimple_carla'

# TRAIN
epoch = 50
batch_size = 8
optimizer = 'Adam'
learning_rate = 4e-4
weight_decay = 1e-4
momentum = 0.9

scheduler = 'cos'
gamma = 0.1
warmup = 'linear'
warmup_iters = 50

# NETWORK
backbone = '18'
griding_num = 100
use_aux = True

# LOSS
sim_loss_w = 1.0
shp_loss_w = 0.0

# EXP
note = 'carla_finetune'
log_path = '/home/mariofb/tfg_carla/ufld_logs'

# FINETUNE or RESUME MODEL PATH
finetune = '/home/mariofb/tfg_carla/saved_models/ufld_carla_best.pth'
resume = None

# TEST
test_model = None
test_work_dir = None

num_lanes = 4