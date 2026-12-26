/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "execute_selector.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "alg_attrs_registry.h"
#include "alg_env_config.h"
#include "alg_parse.h"
#include "auto_selector_base.h"
#include "cost_table.h"
#include "hccl_common.h"
#include "log.h"
#include "op_common.h"
#include "selector_engine.h"
#include "selector_registry.h"

namespace ops_hccl {
namespace {

    bool HasEffectiveHcclAlgoConfig(HcclComm comm)
    {
        if (comm == nullptr) {
            return false;
        }
        std::string algoConfig;
        bool fromEnv = false;
        HcclResult commGetRet = HCCL_SUCCESS;
        ReadHcclAlgoConfig(comm, algoConfig, fromEnv, commGetRet);
        if (algoConfig.empty()) {
            return false;
        }
        return true;
    }

    bool IsNdaLegacyAlgorithm(const AlgAttrs& attrs)
    {
        return std::any_of(attrs.algoTypes.begin(), attrs.algoTypes.end(), [](AlgoType type) {
            return NDA_VARIANT_ALGO_TYPES.count(type) > 0;
        });
    }

    bool IsLegacyCandidateOpEligible(
        const OpParam& opParam, TopoInfoWithNetLayerDetails* topoInfo, const AlgAttrs& attrs, std::string& reason)
    {
        OpMatchResult opResult = CheckAlgoMatchOpWithReason(attrs, opParam, topoInfo, false);
        if (!opResult.matched) {
            reason = "op filter: " + opResult.reason;
            return false;
        }
        return true;
    }

    void BuildLegacyHcclAlgoContext(
        HcclComm comm, const OpParam& opParam, TopoInfoWithNetLayerDetails* topoInfo, OpExecuteConfig origConfig,
        const CostModel*& cm, std::vector<std::pair<OpExecuteConfig, int>>& enginePriority, bool& enabled)
    {
        enabled = false;
        cm = nullptr;
        if (opParam.isMc2) {
            return;
        }
        if (comm == nullptr || topoInfo == nullptr || !EqualTo950(topoInfo->deviceType)
            || topoInfo->level0Topo != Level0Shape::CLOS) {
            return;
        }

        enginePriority = GetEnginePriority(origConfig);
        const std::string legacyTag
            = SelectorEngine::MakeCostModelTag(origConfig, true, topoInfo->allDpuSupportFeatures);

        void* ctxPtr = nullptr;
        uint64_t ctxSize = 0;
        if (HcclEngineCtxGet(comm, legacyTag.c_str(), CommEngine::COMM_ENGINE_CPU, &ctxPtr, &ctxSize) == HCCL_SUCCESS) {
            cm = static_cast<const CostModel*>(ctxPtr);
            enabled = (cm != nullptr);
            return;
        }

        if (!HasEffectiveHcclAlgoConfig(comm)) {
            return;
        }

        CostModel* builtCm = nullptr;
        HcclResult ret = SelectorEngine::Global()->InitCostModel(comm, topoInfo, opParam, builtCm, true);
        if (ret != HCCL_SUCCESS || builtCm == nullptr) {
            HCCL_WARNING(
                "[LegacyHcclAlgo] InitCostModel failed, ret=%d, HCCL_ALGO preferred is disabled and fallback to old "
                "selection.",
                static_cast<int>(ret));
            return;
        }
        cm = builtCm;
        enabled = true;
    }

    bool TrySelectLegacyPreferred(
        OpParam& opParam, TopoInfoWithNetLayerDetails* topoInfo, const CostModel* cm,
        const std::vector<std::pair<OpExecuteConfig, int>>& enginePriority, bool enabled, std::string& selectAlgName)
    {
        if (!enabled || opParam.isMc2 || topoInfo == nullptr || cm == nullptr) {
            return false;
        }
        const AlgAttrs* bestAttrs = nullptr;
        std::string bestName;
        size_t bestEngineOrder = 0;
        bool sawPreferredCandidate = false;
        for (int i = 0; i < cm->count; ++i) {
            const CostAlgoParams& algo = cm->costAlgoParams[i];
            if (algo.algName == nullptr || algo.count <= 0 || algo.hcclAlgoPriority <= 0) {
                continue;
            }
            const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algo.algName);
            if (attrs == nullptr || attrs->opType != opParam.opType) {
                continue;
            }
            size_t engineOrder = 0;
            bool engineMatched = false;
            for (size_t j = 0; j < enginePriority.size(); ++j) {
                if (enginePriority[j].first == attrs->engine) {
                    engineOrder = j;
                    engineMatched = true;
                    break;
                }
            }
            if (!engineMatched) {
                continue;
            }
            sawPreferredCandidate = true;
            if (bestAttrs != nullptr) {
                if (engineOrder > bestEngineOrder || (engineOrder == bestEngineOrder && bestName <= algo.algName)) {
                    continue;
                }
            }
            std::string reason;
            if (!IsLegacyCandidateOpEligible(opParam, topoInfo, *attrs, reason)) {
                HCCL_WARNING(
                    "[LegacyHcclAlgo] HCCL_ALGO preferred algName=%s skipped: %s, try next candidate.", algo.algName,
                    reason.c_str());
                continue;
            }
            bestAttrs = attrs;
            bestName = algo.algName;
            bestEngineOrder = engineOrder;
        }
        if (bestAttrs == nullptr) {
            if (sawPreferredCandidate) {
                HCCL_WARNING("[LegacyHcclAlgo] all HCCL_ALGO preferred candidates skipped, fallback to old selection.");
            }
            return false;
        }
        selectAlgName = bestName;
        const bool isNdaAlgo = IsNdaLegacyAlgorithm(*bestAttrs);
        opParam.opExecuteConfig = isNdaAlgo ? OpExecuteConfig::AICPU_TS : bestAttrs->engine;
        if (isNdaAlgo) {
            opParam.engine = CommEngine::COMM_ENGINE_AICPU_TS;
        }
        HCCL_INFO(
            "[LegacyHcclAlgo] selected preferred algName=%s engine=%d.", bestName.c_str(),
            static_cast<int>(opParam.opExecuteConfig));
        return true;
    }

} // namespace

ExecuteSelector::ExecuteSelector() {}

HcclResult
ExecuteSelector::Run(OpParam& opParam, TopoInfoWithNetLayerDetails* topoInfo, std::string& selectAlgName) const
{
    HCCL_DEBUG("[Algo][Selector] Run.");
    const OpExecuteConfig origConfig = opParam.opExecuteConfig;
    const CostModel* legacyCm = nullptr;
    std::vector<std::pair<OpExecuteConfig, int>> legacyEnginePriority;
    bool legacyEnabled = false;
    BuildLegacyHcclAlgoContext(
        opParam.hcclComm, opParam, topoInfo, origConfig, legacyCm, legacyEnginePriority, legacyEnabled);
    if (TrySelectLegacyPreferred(opParam, topoInfo, legacyCm, legacyEnginePriority, legacyEnabled, selectAlgName)) {
        return HcclResult::HCCL_SUCCESS;
    }
    std::map<u32, AutoSelectorBase*> selectors = SelectorRegistry::Global()->GetAllSelectors();

    if (opParam.isMc2) {
        auto iter = selectors.find(18);
        if (iter == selectors.end()) {
            HCCL_ERROR("[Algo][Selector] CCU selector is not registered.");
            return HcclResult::HCCL_E_NOT_SUPPORT;
        }
        if (iter->second->Select(opParam, topoInfo, selectAlgName) == SelectorStatus::MATCH) {
            HCCL_INFO(
                "[Algo][Selector] The ccu selector[priority of %u] is matched, the selected algo type is %s",
                iter->first, selectAlgName.c_str());
            return HcclResult::HCCL_SUCCESS;
        }
        HCCL_ERROR("[Algo][Selector] CCU selector can not match for optype[%d].", opParam.opType);
        return HcclResult::HCCL_E_NOT_SUPPORT;
    }

    selectors = SelectorRegistry::Global()->GetSelectorsByOpType(opParam.opType);
    HCCL_INFO("[Algo][Selector] The number of selectors for optype[%d] is [%zu].", opParam.opType, selectors.size());
    for (auto iter : selectors) {
        HCCL_DEBUG("[Algo][Selector] The selector[priority of %u] is running.", iter.first);
        if (iter.second->Select(opParam, topoInfo, selectAlgName) == SelectorStatus::MATCH) {
            HCCL_INFO(
                "[Algo][Selector] The selector[priority of %u] is matched, the selected algo type is %s", iter.first,
                selectAlgName.c_str());
            return HcclResult::HCCL_SUCCESS;
        }
    }

    HCCL_ERROR(
        "[Algo][Selector] No supported algorithm for optype[%d], opExecuteConfig[%d].",
        static_cast<int>(opParam.opType), static_cast<int>(opParam.opExecuteConfig));
    return HcclResult::HCCL_E_NOT_SUPPORT;
}

} // namespace ops_hccl
