/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 两级纯 CLOS 组网放行与算子白名单收口 UT（MR !4158）
// 被测对象：RefreshSymmetricMemory / IsTwoLevelClosSymMemAllowedOp（op_common.cc）
//           IsReduceOpSymMemDeterministic 的 MultiLink 白名单（sym_mem_gate.cc）
// 覆盖点：
//   1. AICPU_TS + 两级以内纯 CLOS 拓扑放行 ReduceScatter（SoleNHRMultiLink）
//   2. 组网门禁否决：非 CLOS 层、超过两级、AIV 引擎
//   3. ReduceScatter 参数门禁：in-place、INT64、PROD、非白名单算法
//   4. 算子白名单收口：ReduceScatter 放行、ReduceScatterV 拒（与 RS 同 case 分支但不进白名单）
//   5. MultiLink 算法两级以内纯 CLOS 放行，超过两级或含 MESH 层拒绝

#include <gtest/gtest.h>

#include "hcomm_stub.h"
#include "op_common.h"
#include "topo_helper.h"
#include "securec.h"

using namespace ops_hccl;
using namespace ut_stub;

namespace {
constexpr s64 UT_ALTERNATE_MAINBOARD_ID = 0x47;

class TwoLevelClosSymMemGateTest : public testing::Test {
protected:
    void SetUp() override
    {
        UtSymWinStubReset();
        UtDeviceStubReset();
        param_ = OpParam{};
        topo_ = TopoInfoWithNetLayerDetails{};
        param_.opMode = OpMode::OPBASE;
        param_.engine = CommEngine::COMM_ENGINE_AICPU_TS;
        // 两级纯 CLOS 通道按入口机型放行：按 950 设备构造
        param_.deviceType = HcclDevType::DEV_TYPE_950;
        param_.hcclComm = reinterpret_cast<void*>(0x1);
        param_.inputPtr = reinterpret_cast<void*>(0x1000);
        param_.inputSize = 4096;
        param_.outputPtr = reinterpret_cast<void*>(0x2000);
        param_.outputSize = 512;
        param_.reduceType = HcclReduceOp::HCCL_REDUCE_SUM;
        param_.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
        param_.vDataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
        // 纯 CLOS 单级组网：server（MESH_1D）与 UBX（MESH_1D_CLOS）分支均不成立，
        // 隔离两级纯 CLOS 条件单独对放行结果的影响
        topo_.level0Topo = Level0Shape::CLOS;
        SetClosTopoLevels(TOPO_LEVEL_NUM_1);
        param_.opType = HcclCMDType::HCCL_CMD_REDUCE_SCATTER;
        SetAlg("AicpuReduceScatterSoleNHRMultiLink");
    }

    void SetClosTopoLevels(u32 levelNum) { ut_stub::SetClosTopoLevels(topo_, levelNum); }

    void SetAlg(const char* algName) { ASSERT_EQ(strcpy_s(param_.algName, sizeof(param_.algName), algName), EOK); }

    void SetMainboard(s64 mainboardId)
    {
        g_utMainboardInfoOk = true;
        g_utMainboardId = mainboardId;
    }

    OpParam param_;
    TopoInfoWithNetLayerDetails topo_;
};

// ---------------- 两级纯 CLOS 组网放行 ReduceScatter ----------------

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterMultiLinkAllowed)
{
    // 两级纯 CLOS + AICPU_TS + SoleNHRMultiLink + 非 in-place/非64位/非PROD → 放行，双侧探测
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_TRUE(param_.supportSymmetricMemory);
    EXPECT_EQ(g_utSymWinGetCalls, 2U);
    EXPECT_NE(param_.inputSymWindow, nullptr);
    EXPECT_NE(param_.outputSymWindow, nullptr);
}

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterAllowedOnTwoLevelClosTopology)
{
    SetClosTopoLevels(TOPO_LEVEL_NUM_2);
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_TRUE(param_.supportSymmetricMemory);
    EXPECT_EQ(g_utSymWinGetCalls, 2U);
}

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterRejectedOnTwoLevelMeshClosTopology)
{
    SetClosTopoLevels(TOPO_LEVEL_NUM_2);
    topo_.topoInstDetailsOfLayer[1].topoInstNum = 2;
    topo_.topoInstDetailsOfLayer[1].rankNumForTopoType[CommTopo::COMM_TOPO_1DMESH] = {1};
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_FALSE(param_.supportSymmetricMemory);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterRejectedOnThreeLevelTopology)
{
    SetClosTopoLevels(TOPO_LEVEL_NUM_3);
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_FALSE(param_.supportSymmetricMemory);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosSymMemGateTest, ReduceScatterAllowedRegardlessOfMainboard)
{
    SetMainboard(UT_ALTERNATE_MAINBOARD_ID);
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_TRUE(param_.supportSymmetricMemory);
    EXPECT_EQ(g_utSymWinGetCalls, 2U);
}

TEST_F(TwoLevelClosSymMemGateTest, ReduceScatterAllowedWhenMainboardUnavailable)
{
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_TRUE(param_.supportSymmetricMemory);
    EXPECT_EQ(g_utSymWinGetCalls, 2U);
}

TEST_F(TwoLevelClosSymMemGateTest, ReduceScatterAllowedOnDeviceQueryFailure)
{
    g_utDeviceQueryOk = false;
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_TRUE(param_.supportSymmetricMemory);
    EXPECT_EQ(g_utSymWinGetCalls, 2U);
}

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterRejectedOnAivEngine)
{
    // 非 UBX + AIV 引擎在基础门禁直接返回，两级纯 CLOS 条件不参与
    param_.engine = CommEngine::COMM_ENGINE_AIV;
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_FALSE(param_.supportSymmetricMemory);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

// ---------------- ReduceScatter 参数门禁（两级纯 CLOS 组网下同样生效） ----------------

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterRejectedOnInplace)
{
    param_.inputPtr = param_.outputPtr;
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_FALSE(param_.supportSymmetricMemory);
}

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterRejectedOnInt64)
{
    // RS 走 DataDes.dataType：64 位整型被 IsReduceOpSymMemAllowed 拦截
    param_.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_INT64;
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_FALSE(param_.supportSymmetricMemory);
}

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterRejectedOnProd)
{
    param_.reduceType = HcclReduceOp::HCCL_REDUCE_PROD;
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_FALSE(param_.supportSymmetricMemory);
}

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterRejectedOnUnknownAlg)
{
    SetAlg("AicpuReduceScatterUnknown");
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_FALSE(param_.supportSymmetricMemory);
}

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterRejectedOnStrictOrderedMeshAlg)
{
    // StrictOrderedMesh 不在确定性白名单：两级纯 CLOS 组网下选到也不能开对称内存
    SetAlg("AicpuReduceScatterStrictOrderedMesh");
    EXPECT_FALSE(IsReduceOpSymMemDeterministic(
        "AicpuReduceScatterStrictOrderedMesh", &topo_, HcclCMDType::HCCL_CMD_REDUCE_SCATTER));
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_FALSE(param_.supportSymmetricMemory);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterRejectedOnSoleNhrAicpuReduceAlg)
{
    // SoleNHRAicpuReduce 与 SoleNHR 前缀相同但不是同一算法：白名单为精确匹配，不能误放行
    SetAlg("AicpuReduceScatterSoleNHRAicpuReduce");
    EXPECT_FALSE(IsReduceOpSymMemDeterministic(
        "AicpuReduceScatterSoleNHRAicpuReduce", &topo_, HcclCMDType::HCCL_CMD_REDUCE_SCATTER));
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_FALSE(param_.supportSymmetricMemory);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

// ---------------- 算子白名单收口（IsTwoLevelClosSymMemAllowedOp） ----------------

TEST_F(TwoLevelClosSymMemGateTest, TwoLevelClosReduceScatterVRejectedByOpWhitelist)
{
    // RSV 不在两级纯 CLOS 白名单：switch 内条件全部满足也会被尾部收口剔除
    param_.opType = HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V;
    SetAlg("AicpuReduceScatterVSoleMeshChunk");
    EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
    EXPECT_FALSE(param_.supportSymmetricMemory);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

// ---------------- MultiLink 算法白名单的级数边界 ----------------

TEST_F(TwoLevelClosSymMemGateTest, MultiLinkAlgAllowedOnUpToTwoLevelClos)
{
    EXPECT_TRUE(IsReduceOpSymMemDeterministic(
        "AicpuReduceScatterSoleNHRMultiLink", &topo_, HcclCMDType::HCCL_CMD_REDUCE_SCATTER));
    SetClosTopoLevels(TOPO_LEVEL_NUM_2);
    EXPECT_TRUE(IsReduceOpSymMemDeterministic(
        "AicpuReduceScatterSoleNHRMultiLink", &topo_, HcclCMDType::HCCL_CMD_REDUCE_SCATTER));
    SetClosTopoLevels(TOPO_LEVEL_NUM_3);
    EXPECT_FALSE(IsReduceOpSymMemDeterministic(
        "AicpuReduceScatterSoleNHRMultiLink", &topo_, HcclCMDType::HCCL_CMD_REDUCE_SCATTER));
    SetClosTopoLevels(TOPO_LEVEL_NUM_1);
    topo_.topoInstDetailsOfLayer[0].rankNumForTopoType.clear();
    topo_.topoInstDetailsOfLayer[0].rankNumForTopoType[CommTopo::COMM_TOPO_1DMESH] = {1};
    EXPECT_FALSE(IsReduceOpSymMemDeterministic(
        "AicpuReduceScatterSoleNHRMultiLink", &topo_, HcclCMDType::HCCL_CMD_REDUCE_SCATTER));
}
} // namespace
