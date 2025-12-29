import numpy as np
import torch

class DataProcessor:
    """论文3.1.2节：数据预处理（3σ异常修复+min-max归一化）"""
    @staticmethod
    def detect_and_fix_outliers(data):
        """3σ准则异常值修复"""
        mu = np.mean(data)
        sigma = np.std(data)
        threshold = 3 * sigma
        outliers = np.abs(data - mu) > threshold
        
        # 线性插值修复异常值
        fixed_data = data.copy()
        for i in range(len(fixed_data)):
            if outliers[i]:
                if i == 0:
                    fixed_data[i] = fixed_data[i+1] if len(fixed_data) > 1 else mu
                elif i == len(fixed_data)-1:
                    fixed_data[i] = fixed_data[i-1]
                else:
                    fixed_data[i] = (fixed_data[i-1] + fixed_data[i+1]) / 2
        return fixed_data

    @staticmethod
    def min_max_normalize(data, min_val=None, max_val=None):
        """min-max归一化到[0,1]"""
        if min_val is None:
            min_val = np.min(data)
        if max_val is None:
            max_val = np.max(data)
        if max_val == min_val:
            return np.zeros_like(data), min_val, max_val
        normalized = (data - min_val) / (max_val - min_val)
        return normalized, min_val, max_val

class MetricCalculator:
    """论文实验章节：指标计算（命中率、延迟、预测误差）"""
    @staticmethod
    def calculate_hr(hit_count, total_count):
        """缓存命中率"""
        return hit_count / total_count if total_count > 0 else 0.0

    @staticmethod
    def calculate_pred_error(pred, real):
        """预测误差（δ_p = |pred - real| / pred）"""
        return np.abs(pred - real) / pred if pred != 0 else 0.0

    @staticmethod
    def calculate_avg_lat(latency_list):
        """平均访问延迟"""
        return np.mean(latency_list) if latency_list else 0.0