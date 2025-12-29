import numpy as np
import torch
from perception import DataGenerator
from prediction import GRU2LSTMAttention, PredictionTrainer
from decision import EdgeAgent, FederatedServer, RewardCalculator
from execution import CacheManager
from feedback import FeedbackOptimizer
from utils import MetricCalculator

def main():
    # 1. 初始化参数
    num_nodes = 5  # 边缘节点数量
    num_time_steps = 1000  # 模拟时间步
    federated_interval = 500  # 联邦聚合周期（时间步）
    seq_len = 10  # 预测模型时间窗口长度

    # 2. 初始化各模块
    # 2.1 感知层：数据生成
    data_gen = DataGenerator(num_nodes=num_nodes, num_time_steps=num_time_steps)
    # 2.2 预测层：模型与训练器
    pred_model = GRU2LSTMAttention(input_dim=11)
    pred_trainer = PredictionTrainer(pred_model)
    # 2.3 决策层：联邦服务器+边缘智能体
    fed_server = FederatedServer(num_agents=num_nodes)
    agents = [EdgeAgent(agent_id=i) for i in range(num_nodes)]
    reward_calc = RewardCalculator()
    # 2.4 执行层：缓存管理器（每个节点1个）
    cache_managers = [CacheManager(node_id=i) for i in range(num_nodes)]
    # 设置备用节点（节点i的备用节点为(i+1)%num_nodes）
    for i in range(num_nodes):
        cache_managers[i].backup_node = (i + 1) % num_nodes
    # 2.5 反馈层：闭环优化
    feedback_opt = FeedbackOptimizer(pred_model, agents, cache_managers)

    # 3. 模拟训练数据（预训练预测模型，简化为100步）
    print("Pre-training prediction model...")
    for t in range(100):
        # 生成训练数据（批量大小32，序列长度10）
        batch_size = 32
        x_batch = []
        type_batch = []
        true_p_batch = []
        true_lat_batch = []
        true_v_batch = []
        
        for _ in range(batch_size):
            seq = []
            type_seq = []
            for _ in range(seq_len):
                feat = data_gen.generate_perception_data(t)
                seq.append(feat)
                type_seq.append(feat[3:6])  # 数据类型独热编码（feat[3-5]）
            x_batch.append(seq)
            type_batch.append(type_seq[-1])  # 取最后一个时间步的类型
            
            # 模拟真实值（简化：基于特征生成）
            true_p = np.random.uniform(1, 100)  # popularity:1-100次/小时
            true_lat = np.random.uniform(10, 200)  # 延迟:10-200ms
            true_v = np.random.uniform(0.1, 0.9)  # 价值衰减:0.1-0.9
            true_p_batch.append(true_p)
            true_lat_batch.append(true_lat)
            true_v_batch.append(true_v)
        
        # 转换为张量
        x_tensor = torch.tensor(x_batch, dtype=torch.float32)
        type_tensor = torch.tensor(type_batch, dtype=torch.float32)
        true_p_tensor = torch.tensor(true_p_batch, dtype=torch.float32)
        true_lat_tensor = torch.tensor(true_lat_batch, dtype=torch.float32)
        true_v_tensor = torch.tensor(true_v_batch, dtype=torch.float32)
        
        # 训练预测模型
        loss, p_err = pred_trainer.train_step(
            x_tensor, type_tensor, true_p_tensor, true_lat_tensor, true_v_tensor
        )
        if t % 10 == 0:
            print(f"Pre-train step {t}, Loss={loss:.4f}, Avg P_err={p_err:.2%}")

    # 4. 完整流程模拟（感知→预测→决策→执行→反馈）
    print("\nStarting full simulation...")
    hit_count = 0
    total_count = 0
    latency_list = []
    true_p_history = []
    pred_p_history = []

    for t in range(num_time_steps):
        # 4.1 感知层：采集数据
        perception_feat = data_gen.generate_perception_data(t)
        data_type = np.argmax(perception_feat[3:6])  # 数据类型（0/1/2）
        data_id = f"data_{t}_{data_type}"  # 生成唯一数据ID
        data_size = perception_feat[6] * 2000  # 反归一化数据大小（KB）
        type_onehot = perception_feat[3:6]  # 类型独热编码

        # 4.2 选择边缘节点（随机选择未故障节点）
        available_nodes = [i for i in range(num_nodes) if not cache_managers[i].is_failed]
        if not available_nodes:
            print(f"t={t}: All nodes failed, skip this step")
            continue
        node_id = np.random.choice(available_nodes)
        agent = agents[node_id]
        cache_manager = cache_managers[node_id]

        # 4.3 预测层：预测popularity、延迟、价值衰减
        pred_p, pred_lat, pred_v = pred_trainer.predict(perception_feat, type_onehot)
        # 反归一化预测值
        pred_p = np.clip(pred_p, 1, 100)  # popularity:1-100次/小时
        pred_lat = np.clip(pred_lat, 10, 200)  # 延迟:10-200ms
        pred_v = np.clip(pred_v, 0.1, 0.9)  # 价值衰减:0.1-0.9
        # 模拟真实值（用于误差计算）
        true_p = np.random.normal(pred_p, pred_p * 0.1)  # 真实值围绕预测值波动
        true_lat = np.random.normal(pred_lat, pred_lat * 0.1)
        true_p_history.append(true_p)
        pred_p_history.append(pred_p)

        # 4.4 决策层：FMADDPG生成缓存分区比例
        # 构建智能体状态（133维：11维感知+122维扩展（简化为0填充））
        agent_state = np.concatenate([perception_feat, np.zeros(122)])
        # 选择动作（缓存分区比例）
        cache_ratio = agent.select_action(agent_state)
        # 更新缓存分区
        cache_manager.update_cache_ratio(cache_ratio)

        # 4.5 执行层：缓存与访问数据
        # 缓存数据
        cache_success = cache_manager.cache_data(
            data_id=data_id,
            data_type=data_type,
            size=data_size,
            popularity=pred_p,
            value_decay=pred_v,
            current_t=t
        )
        # 访问数据
        hit, latency = cache_manager.access_data(data_id, data_type, current_t=t)
        if hit:
            hit_count += 1
        total_count += 1
        latency_list.append(latency)

        # 4.6 决策层：存储经验+本地训练
        # 计算奖励
        hr = hit_count / total_count if total_count > 0 else 0.0
        util_mem = cache_manager.used_space / cache_manager.cache_capacity
        pred_error = MetricCalculator.calculate_pred_error(pred_p, true_p)
        reward = reward_calc.calculate_reward(hr, latency, util_mem, pred_error)
        # 生成下一状态（简化为当前状态+随机扰动）
        next_state = agent_state + np.random.normal(0, 0.01, size=agent_state.shape)
        # 存储经验
        agent.store_experience(agent_state, cache_ratio, reward, next_state)
        # 本地训练
        if t % 10 == 0:
            critic_loss, actor_loss = agent.train()

        # 4.7 决策层：联邦聚合（按周期）
        if t % federated_interval == 0 and t != 0:
            print(f"t={t}: Starting federated aggregation...")
            # 收集各智能体参数与样本量
            agent_params = [a.get_parameters() for a in agents]
            agent_samples = [len(a.buffer) for a in agents]
            # 聚合参数
            global_params = fed_server.aggregate_parameters(agent_params, agent_samples)
            # 下发全局参数
            for a in agents:
                a.set_parameters(global_params)

        # 4.8 执行层：故障检测
        # 模拟心跳（95%概率收到心跳）
        heartbeat_received = np.random.random() < 0.95
        cache_manager.check_failure(heartbeat_received)

        # 4.9 反馈层：闭环优化
        avg_hr = hit_count / total_count if total_count > 0 else 0.0
        avg_lat = np.mean(latency_list) if latency_list else 0.0
        feedback_opt.run_feedback(t, pred_p, true_p, pred_lat, true_lat, avg_hr, avg_lat)

        # 4.10 日志输出（按周期）
        if t % 100 == 0 and t != 0:
            avg_hr = hit_count / total_count
            avg_lat = np.mean(latency_list)
            avg_p_err = np.mean([MetricCalculator.calculate_pred_error(p, tp) for p, tp in zip(pred_p_history[-100:], true_p_history[-100:])])
            print(f"t={t}: Avg HR={avg_hr:.2%}, Avg Lat={avg_lat:.1f}ms, Avg P_err={avg_p_err:.2%}, Cache Used={cache_manager.used_space/cache_manager.cache_capacity:.2%}")

    # 5. 最终结果输出
    final_hr = hit_count / total_count
    final_avg_lat = np.mean(latency_list)
    final_avg_p_err = np.mean([MetricCalculator.calculate_pred_error(p, tp) for p, tp in zip(pred_p_history, true_p_history)])
    print("\nSimulation finished!")
    print(f"Final Metrics: Avg HR={final_hr:.2%}, Avg Lat={final_avg_lat:.1f}ms, Avg P_err={final_avg_p_err:.2%}")

if __name__ == "__main__":
    main()