/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <set>
#include <string>
#include <utility>
#include <vector>

#include "alg_attrs_registry.h"
#include "cost_model.h"
#include "selector_test_common.h"

namespace {
using inline_reduce_ut::ResetSelectorState;
using ops_hccl::AlgAttrs;
using ops_hccl::AlgAttrsRegistry;
using ops_hccl::CheckAlgoMatchTopoWithReason;
using ops_hccl::LEVEL0_TOPO_CLOS;
using ops_hccl::LEVEL0_TOPO_MESH_1D_CLOS;
using ops_hccl::Level0Shape;
using ops_hccl::TOPO_LEVEL_NUM_3;
using ops_hccl::TopoInfoWithNetLayerDetails;
using ops_hccl::UNSUPPORTED_64BIT;

constexpr const char* AR_NDA = "DpuAllReduceSequenceNHRMeshNDA";
constexpr const char* RS_NDA = "DpuReduceScatterSequenceNHRMeshNDA";
constexpr const char* AR_MESH_NHR_NDA = "DpuAllReduceSequenceMeshNHRNDA";
constexpr const char* AR_NHR_NHR_NDA = "DpuAllReduceSequenceNHRNHRNDA";
constexpr const char* RS_NHR_NHR_NDA = "DpuReduceScatterSequenceNHRNHRNDA";

TopoInfoWithNetLayerDetails MakeClosTopo(bool pcieMix, HcclDevType devType = HcclDevType::DEV_TYPE_950)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.deviceType = devType;
    topo.hostDpuOnly = true;
    topo.userRankSize = 16;
    topo.deviceNumPerModule = 8;
    topo.topoLevelNums = TOPO_LEVEL_NUM_3;
    topo.level0Topo = Level0Shape::CLOS;
    topo.level0PcieMix = pcieMix;
    topo.netLayerDetails.localNetInsSizeOfLayer = {8, 2};
    return topo;
}

TopoInfoWithNetLayerDetails
MakeMeshClosTopo(bool pcieMix = false, u32 deviceNumPerModule = 8, std::vector<u32> localNetIns = {8, 2})
{
    TopoInfoWithNetLayerDetails topo{};
    topo.deviceType = HcclDevType::DEV_TYPE_950;
    topo.hostDpuOnly = true;
    topo.userRankSize = 16;
    topo.deviceNumPerModule = deviceNumPerModule;
    topo.topoLevelNums = TOPO_LEVEL_NUM_3;
    topo.level0Topo = Level0Shape::MESH_1D_CLOS;
    topo.level0PcieMix = pcieMix;
    topo.Level1Nhr = true;
    topo.netLayerDetails.localNetInsSizeOfLayer = localNetIns;
    return topo;
}

class NdaClosAttrsTest : public testing::Test {
protected:
    void SetUp() override
    {
        ResetSelectorState();
        inline_reduce_ut::SetNdaSupported(true);
    }

    void TearDown() override { ResetSelectorState(); }
};

TEST_F(NdaClosAttrsTest, RegistersNdaOnlyOn950ClosThreeLevel)
{
    const std::pair<const char*, const char*> algNames[] = {{AR_NDA, "AllReduce"}, {RS_NDA, "ReduceScatter"}};
    for (const auto& [algName, scene] : algNames) {
        SCOPED_TRACE(scene);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
        ASSERT_NE(attrs, nullptr);
        EXPECT_EQ(attrs->topo.supportLevel0Topos, LEVEL0_TOPO_CLOS);
        EXPECT_EQ(attrs->topo.minTopoLevelNum, TOPO_LEVEL_NUM_3);
        EXPECT_EQ(attrs->topo.maxTopoLevelNum, TOPO_LEVEL_NUM_3);
        EXPECT_TRUE(attrs->topo.isHostDpuOnly);
        EXPECT_TRUE(attrs->topo.isSupportLevel1Nhr);
        EXPECT_FALSE(attrs->topo.isSupportLevel0PcieMix);
        EXPECT_EQ(attrs->topo.supportDevTypes, std::set<HcclDevType>{HcclDevType::DEV_TYPE_950});
        EXPECT_FALSE(attrs->op.isSupportProd);
        EXPECT_EQ(attrs->op.unsupportedDataTypes, UNSUPPORTED_64BIT);
        EXPECT_NE(attrs->topo.topoPrecondCheck, nullptr);
    }
}

TEST_F(NdaClosAttrsTest, PreconditionsCheckNdaSupport)
{
    const std::pair<const char*, const char*> algNames[] = {{AR_NDA, "AllReduce"}, {RS_NDA, "ReduceScatter"}};
    for (const auto& [algName, scene] : algNames) {
        SCOPED_TRACE(scene);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
        ASSERT_NE(attrs, nullptr);
        ASSERT_NE(attrs->topo.topoPrecondCheck, nullptr);

        auto normalTopo = MakeClosTopo(false);
        inline_reduce_ut::SetNdaCapability(normalTopo, true);
        EXPECT_TRUE(attrs->topo.topoPrecondCheck(&normalTopo));

        auto noNdaTopo = MakeClosTopo(false);
        inline_reduce_ut::SetNdaCapability(noNdaTopo, false);
        EXPECT_FALSE(attrs->topo.topoPrecondCheck(&noNdaTopo));
    }
}

TEST_F(NdaClosAttrsTest, CostModelFiltersDeviceAndPcieMix)
{
    const std::pair<const char*, const char*> algNames[] = {{AR_NDA, "AllReduce"}, {RS_NDA, "ReduceScatter"}};
    for (const auto& [algName, scene] : algNames) {
        SCOPED_TRACE(scene);
        auto supportedTopo = MakeClosTopo(false);
        inline_reduce_ut::SetNdaCapability(supportedTopo, true);
        EXPECT_TRUE(CheckAlgoMatchTopoWithReason(algName, &supportedTopo, false).matched);

        auto pcieMixTopo = MakeClosTopo(true);
        inline_reduce_ut::SetNdaCapability(pcieMixTopo, true);
        auto pcieMixResult = CheckAlgoMatchTopoWithReason(algName, &pcieMixTopo, false);
        EXPECT_FALSE(pcieMixResult.matched);
        EXPECT_EQ(pcieMixResult.reason, "level0PcieMix=true, isSupportLevel0PcieMix=false");

        auto deviceTopo = MakeClosTopo(false, HcclDevType::DEV_TYPE_960);
        inline_reduce_ut::SetNdaCapability(deviceTopo, true);
        auto deviceResult = CheckAlgoMatchTopoWithReason(algName, &deviceTopo, false);
        EXPECT_FALSE(deviceResult.matched);
        EXPECT_EQ(
            deviceResult.reason,
            "deviceType=" + std::to_string(static_cast<int>(HcclDevType::DEV_TYPE_960)) + " not in supportDevTypes");
    }
}

TEST_F(NdaClosAttrsTest, SequenceNhrNdaAttrsSupportMesh1DClosAndLevel1Nhr)
{
    auto meshClosTopo = MakeMeshClosTopo();
    inline_reduce_ut::SetNdaCapability(meshClosTopo, true);
    const char* names[] = {AR_MESH_NHR_NDA, AR_NHR_NHR_NDA};
    for (const char* name : names) {
        SCOPED_TRACE(name);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(name);
        ASSERT_NE(attrs, nullptr);
        EXPECT_TRUE(attrs->topo.isSupportLevel1Nhr);
        EXPECT_EQ(attrs->topo.supportLevel0Topos, LEVEL0_TOPO_MESH_1D_CLOS);
        auto result = CheckAlgoMatchTopoWithReason(name, &meshClosTopo, false);
        EXPECT_TRUE(result.matched) << result.reason;
    }

    // 仅支持 MESH_1D_CLOS，MESH_1D 不应匹配
    auto mesh1dTopo = MakeMeshClosTopo();
    mesh1dTopo.level0Topo = Level0Shape::MESH_1D;
    inline_reduce_ut::SetNdaCapability(mesh1dTopo, true);
    auto mesh1dResult = CheckAlgoMatchTopoWithReason(AR_MESH_NHR_NDA, &mesh1dTopo, false);
    EXPECT_FALSE(mesh1dResult.matched);
}

TEST_F(NdaClosAttrsTest, NhrNhrNdaPreconditionsRejectSingleCardAndPcieMix)
{
    const char* names[] = {AR_NHR_NHR_NDA, RS_NHR_NHR_NDA};
    for (const char* name : names) {
        SCOPED_TRACE(name);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(name);
        ASSERT_NE(attrs, nullptr);
        ASSERT_NE(attrs->topo.topoPrecondCheck, nullptr);

        auto okTopo = MakeMeshClosTopo();
        inline_reduce_ut::SetNdaCapability(okTopo, true);
        EXPECT_TRUE(attrs->topo.topoPrecondCheck(&okTopo));

        auto pcieMixTopo = MakeMeshClosTopo(true);
        inline_reduce_ut::SetNdaCapability(pcieMixTopo, true);
        EXPECT_FALSE(attrs->topo.topoPrecondCheck(&pcieMixTopo));

        auto oneDevTopo = MakeMeshClosTopo(false, 1);
        inline_reduce_ut::SetNdaCapability(oneDevTopo, true);
        EXPECT_FALSE(attrs->topo.topoPrecondCheck(&oneDevTopo));

        auto instOneTopo = MakeMeshClosTopo(false, 8, {1});
        inline_reduce_ut::SetNdaCapability(instOneTopo, true);
        EXPECT_FALSE(attrs->topo.topoPrecondCheck(&instOneTopo));
    }
}
} // namespace
