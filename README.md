> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 帆船港湾航线精排与海域航段打散及阵风窗口时效重排 (`sail_regatta_rank`)

面向港湾帆船训练基地与离岸训练编队的航线排序引擎，基于 Python 3.11 纯标准库实现船长资格与吃水请求清洗、单趟 Welford 涌浪/阵风特征标准化、平移 LogSumExp 与温度缩放精排、Helmholtz 自由能异常海况拒识、滑动窗海域打散与 `Decimal` 最大余额法配额分配、大风预警半开窗剔除、SQLite WAL 策略版本乐观锁与跨模块配置失效、防篡改台账导出及离线评测。

## 快速运行

### 运行单元测试（纯标准库，零安装）
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 运行 CLI 演示与退化场景演练
```bash
PYTHONPATH=src python3 -m sail_regatta_rank.cli demo
PYTHONPATH=src python3 -m sail_regatta_rank.cli degraded
```

### 船队出航批量推荐（内存预算自适应分批，决策依据落库）
```bash
PYTHONPATH=src python3 -m sail_regatta_rank.cli fleet --input sample_data/fleet_departure_mixed.json --memory-budget-bytes 150000
PYTHONPATH=src python3 -m sail_regatta_rank.cli fleet-plans
```

### 启动 HTTP API 服务（默认端口 8000，Compose 映射 `19416:8000`）
```bash
PYTHONPATH=src python3 -m sail_regatta_rank.cli serve --host 0.0.0.0 --port 8000
```

## 核心子包结构

- `skipper_ctx_prep`：船长资质、船型吃水、航期时间窗清洗与缺失兜底
- `swell_welford_norm`：涌浪高度、阵风风速与航程单趟 Welford 稳健标准化
- `leg_safety_ranker`：平移 LogSumExp/Softmax 适航精排、温度校准、自由能 OOD 拒识与动态掩码批不变性推理
- `sector_div_mixer`：海域航段滑动窗口防连屏打散与 `Decimal` 最大余额法配额分配
- `gust_window_rerank`：大风预警严格半开窗口 `[gale_start, gale_end)` 剔除与适航风窗时间衰减加权
- `regatta_policy_vault`：海域配额与阵风阈值发布/回滚、SQLite WAL `BEGIN IMMEDIATE` 乐观锁与 `config_hash` 广播失效
- `sail_rank_ledger`：航线终排与预警拦截哈希链台账及原子 `os.replace` JSON 导出
- `fleet_batch_planner`：船队合批内存估算、值班机内存预算自适应分批与分批依据 SQLite 落库
- `regatta_eval_suite`：NDCG@K、MRR、海域多样性熵与空集安全评测探针

## 船队批量一致性保证

- `POST /api/rank/fleet` / `cli fleet` 与单船 `POST /api/rank/routes` 共用同一条 6 阶段管线实现：换批、调换输入次序或补 `is_padding` 空位，各队安全分与海域终排次序均与单船试算逐位一致。
- 批量启动时在锁内钉住一份策略快照，整批的适航评分与禁航筛查使用同一生效版本；并发换版或回滚只影响下一批。
- 每队预警只筛查本队航段，拦截原因（`reason_code`、`warning_ids`、明细）逐队写入哈希链台账。
- 合批估计内存超出值班机预算时，系统按预算顺序切块并记录依据（`SPLIT_FOR_MEMORY_BUDGET` 等原因码、估计模型、块划分），可通过 `GET /api/fleet/plans` 或 `cli fleet-plans` 审计。
