/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCLV2_COLL_ALG_SELECTOR_ENGINE
#define HCCLV2_COLL_ALG_SELECTOR_ENGINE

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "alg_param.h"
#include "cost_model.h"
#include "cost_table.h"
#include "log.h"
#include "hccl_res.h"

namespace ops_hccl {

// 候选引擎优先级: {引擎, 优先级}对，数值大者优先；列表顺序即引擎回退顺序
std::vector<std::pair<OpExecuteConfig, int>> GetEnginePriority(OpExecuteConfig opExecuteConfig);

class SelectorEngine {
public:
    static SelectorEngine* Global();

    HcclResult Run(HcclComm comm, OpParam& param, TopoInfoWithNetLayerDetails* topoInfo, std::string& algName);

    // 新选择器算子白名单: 本迭代仅支持 AllReduce/ReduceScatter/AllGather
    static bool IsOpSupported(HcclCMDType opType);

    // 构建并缓存 CostModel：legacy=false 走 costmodel 管线；legacy=true 走老分支管线（step1-4、跳过
    // topoPriority、tunerLoaded=false），使用独立 tag。
    HcclResult InitCostModel(
        HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, CostModel*& cm,
        bool legacy = false);

    // 生成 costModel 缓存 tag；legacy=true 使用独立前缀并携带完整 HostDpu 特性位，非 legacy 按 inline_reduce 位区分。
    static std::string MakeCostModelTag(OpExecuteConfig engine, bool legacy = false, u32 allDpuSupportFeatures = 0);

private:
    SelectorEngine() = default;

    // 调 tuner 改 cost: costModel 已物化 3D 名 + cost_table 生成时已初始化 ABI header + 插件改 cost
    // (未加载或空表跳过, 含 AllToAll(V/VC) dataType 特判);
    // tunerModified 出参标识 cost 表是否被 tuner 改写, 供选路失败时区分死因
    HcclResult TunerEnrichCostTable(HcclComm comm, CostTable& ct, const OpParam& param, bool& tunerModified);

    HcclResult SelectMinCost(
        const CostTable& ct, OpParam& param, bool tunerModified,
        const std::vector<std::pair<OpExecuteConfig, int>>& enginePriority, std::string& algName);

    // 选不到算法时回溯打印所有候选算法被过滤的原因(引擎→topo→executor→op, 与管线阶段一一对应);
    // only 模式(AIV_ONLY/CCU_MS_ONLY/CCU_SCHED_ONLY)额外保留专属报错前缀与明细标题契约(AIV_ONLY 见
    // auto_selector_base.h 的 AIV_ONLY_NOT_MATCH_PREFIX)
    static void LogAlgoNotMatchDetails(HcclComm comm, const OpParam& param, TopoInfoWithNetLayerDetails* topoInfo);

    static std::string QueryTemplateInfo(const std::string& algName);

    static std::string QueryExecutorName(const std::string& algName);

    static void
    LogSelectedAlgo(const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo, const std::string& algName);
};

} // namespace ops_hccl

#endif
