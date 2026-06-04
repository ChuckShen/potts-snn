import tensorflow as tfv
import numpy as np
import random, os

if not os.path.exists('./trained_model'):
    os.makedirs('./trained_model')

tf = tfv.compat.v1
tf.compat.v1.disable_eager_execution()
sigmoid = tf.keras.activations.hard_sigmoid

P1 = 0.6
P2 = 1.9

q      = 3
prob   = 0.005
LENGTH = 40
data_path  = 'data/' + 'q' + str(q) + '/' + 'data' + str(LENGTH) + '/'
files_list = sorted(os.listdir(data_path))

Format       = '.npy'
learningrate = 1e-4
Epoch        = 2000

# ── 温度数值列表（用于逻辑判断） ──────────────────────────────
support_set1 = [round(0.5 + prob*i, 3) for i in range(0, int((P1-0.5)/prob)+2)]
support_set2 = [round(P2  + prob*i, 3) for i in range(0, int((2 -P2)/prob)+1)]
support_set  = support_set1 + support_set2

# ── 温度字符串列表（用于文件名，统一三位小数） ────────────────
support_set1_str = [f"{T:.3f}" for T in support_set1]
support_set2_str = [f"{T:.3f}" for T in support_set2]
support_set_str  = support_set1_str + support_set2_str
print(support_set1_str)
print(support_set2_str)

# ── 锚点数值与字符串 ──────────────────────────────────────────
support_point     = [0.5, 0.6, 0.995, 1.9, 2.0]
support_point_str = [f"{p:.3f}" for p in support_point]

# ─────────────────────────────────────────────────────────────
#  网络定义
# ─────────────────────────────────────────────────────────────

def CNN_Encoder(net):
    net = tf.expand_dims(net, -1)
    net = tf.layers.conv2d(net, filters=32, kernel_size=3, padding='same', activation=tf.nn.relu)
    net = tf.layers.max_pooling2d(net, pool_size=2, strides=2)
    net = tf.layers.conv2d(net, filters=64, kernel_size=3, padding='same', activation=tf.nn.relu)
    net = tf.layers.max_pooling2d(net, pool_size=2, strides=2)
    net = tf.reduce_mean(net, axis=[1, 2])
    net = tf.layers.dense(net, 128, activation=tf.nn.relu)
    return net

def Network(net):
    return CNN_Encoder(net)

def Class(net):
    net = tf.layers.BatchNormalization()(net)
    net = tf.layers.Dense(units=50, activation=None)(net)
    net = tf.nn.swish(tf.layers.BatchNormalization()(net))
    net = tf.layers.Dense(units=1, activation=None)(net)
    net = tf.nn.sigmoid(tf.layers.BatchNormalization()(net))
    return net

# ─────────────────────────────────────────────────────────────
#  读取第一个锚点构型，确定 shape 和 num_sample
#  文件名使用三位小数字符串，例如 0.500.npy
# ─────────────────────────────────────────────────────────────

config_point1 = np.load(data_path + support_point_str[0] + Format)
shape      = np.shape(config_point1)[1:]
num_sample = np.shape(config_point1)[0]

positive = np.ones([num_sample, 1])
negative = np.zeros([num_sample, 1])

# ─────────────────────────────────────────────────────────────
#  计算图
# ─────────────────────────────────────────────────────────────

Input2 = tf.placeholder(tf.float32, shape=(None,)+shape, name='input2')
Input1 = tf.placeholder(tf.float32, shape=(None,)+shape, name='input1')
label  = tf.placeholder(tf.float32, shape=[None, 1],     name='labels')

output1 = Network(Input1)
output2 = Network(Input2)
result  = Class(tf.math.abs(output1 - output2))

loss   = tf.reduce_mean(- tf.reduce_sum(
            label*tf.log(result+1e-8) + (1-label)*tf.log(1-result+1e-8), -1), 0)
solver = tf.train.AdamOptimizer(learningrate).minimize(loss)

sess = tf.Session(config=tf.ConfigProto(log_device_placement=False))
sess.run(tf.global_variables_initializer())
saver = tf.train.Saver()
sess.graph.finalize()

# ─────────────────────────────────────────────────────────────
#  训练循环
#  直接从字符串列表中随机选取温度字符串作为文件名
# ─────────────────────────────────────────────────────────────

for epoch in range(Epoch):
    list1_str = random.choice([support_set1_str, support_set2_str])
    list2_str = random.choice([support_set1_str, support_set2_str])
    P_train1_str = random.choice(list1_str)
    P_train2_str = random.choice(list2_str)

    print('epoch:', epoch)
    print(P_train1_str, P_train2_str)

    if list1_str is list2_str:
        label_train = positive
        print('positive')
    else:
        label_train = negative
        print('negative')

    # 文件名直接使用三位小数字符串，例如 0.500.npy
    data_P1 = np.load(data_path + P_train1_str + Format)
    data_P2 = np.load(data_path + P_train2_str + Format)

    np.random.shuffle(data_P1)
    np.random.shuffle(data_P2)

    feed = {label: label_train, Input1: data_P1, Input2: data_P2}
    _, loss_np = sess.run([solver, loss], feed)
    print(loss_np)
    print()

# ─────────────────────────────────────────────────────────────
#  推断：遍历所有温度文件，计算与各锚点的相似度均值
#  锚点文件名同样使用三位小数字符串
# ─────────────────────────────────────────────────────────────

Result = []

for files in files_list:
    Final = []
    Final.append(float(files.split(".npy")[0]))
    for point_str in support_point_str:
        config_point = np.load(data_path + point_str + Format)
        config       = np.load(data_path + files)
        feed  = {Input1: config, Input2: config_point}
        final = sess.run(result, feed)
        Final.append(np.mean(final))
    print(Final)
    Result.append(Final)

np.savetxt('data/' + 'q' + str(q) + '_' + str(LENGTH) + '_' +
           str(P1) + '_' + str(P2) + '_1' + '.dat', Result)

# ─────────────────────────────────────────────────────────────
#  保存模型
# ─────────────────────────────────────────────────────────────

saver.save(sess, './trained_model/siamese_model.ckpt')
print("模型已保存到 ./trained_model/")
