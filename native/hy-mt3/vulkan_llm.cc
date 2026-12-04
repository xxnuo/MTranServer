#include "gpu_protocol.h"
#include "vulkan_shaders_spv.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using namespace mtran::hy_mt3::gpu;

// --- Minimal Self-Contained Vulkan 1.3/1.4 C ABI (Zero Header Dependency) ---

using VkBool32 = std::uint32_t;
using VkDeviceSize = std::uint64_t;
using VkFlags = std::uint32_t;
using VkDeviceAddress = std::uint64_t;
using VkMemoryPropertyFlags = std::uint32_t;

using VkInstance = struct VkInstance_T*;
using VkPhysicalDevice = struct VkPhysicalDevice_T*;
using VkDevice = struct VkDevice_T*;
using VkQueue = struct VkQueue_T*;
using VkCommandBuffer = struct VkCommandBuffer_T*;
using VkBuffer = std::uint64_t;
using VkDeviceMemory = std::uint64_t;
using VkShaderModule = std::uint64_t;
using VkPipelineLayout = std::uint64_t;
using VkPipeline = std::uint64_t;
using VkPipelineCache = std::uint64_t;
using VkCommandPool = std::uint64_t;
using VkFence = std::uint64_t;
using VkSemaphore = std::uint64_t;

constexpr VkBool32 VK_TRUE = 1;
constexpr VkBool32 VK_FALSE = 0;
constexpr std::int32_t VK_SUCCESS = 0;
constexpr std::uint64_t VK_NULL_H = 0;
constexpr std::uint32_t VK_API_VERSION_1_3 = (1u << 22) | (3u << 12);

constexpr VkFlags VK_QUEUE_COMPUTE_BIT = 0x2u;
constexpr VkMemoryPropertyFlags VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x1u;
constexpr VkMemoryPropertyFlags VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x2u;
constexpr VkMemoryPropertyFlags VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x4u;
constexpr VkMemoryPropertyFlags VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x8u;

constexpr VkFlags VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x1u;
constexpr VkFlags VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x2u;
constexpr VkFlags VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20u;
constexpr VkFlags VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT = 0x00020000u;

constexpr VkFlags VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT = 0x2u;
constexpr VkFlags VK_SHADER_STAGE_COMPUTE_BIT = 0x20u;
constexpr std::uint32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1u;
constexpr VkFlags VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT = 0x2u;
constexpr std::uint32_t VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0u;
constexpr VkFlags VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x2u;
constexpr VkFlags VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x1u;
constexpr VkFlags VK_PIPELINE_STAGE_TRANSFER_BIT = 0x00001000u;
constexpr VkFlags VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800u;
constexpr VkFlags VK_ACCESS_TRANSFER_READ_BIT = 0x00000800u;
constexpr VkFlags VK_ACCESS_TRANSFER_WRITE_BIT = 0x00001000u;
constexpr VkFlags VK_ACCESS_SHADER_READ_BIT = 0x20u;
constexpr VkFlags VK_ACCESS_SHADER_WRITE_BIT = 0x40u;

enum VkStructureType : std::uint32_t {
  VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
  VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
  VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
  VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
  VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
  VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
  VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
  VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
  VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
  VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
  VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
  VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
  VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
  VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
  VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
  VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
  VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO = 1000060000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT16_INT8_FEATURES_KHR = 1000082000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES = 1000083000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES = 1000094000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES = 1000177000,
  VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO = 1000225001,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES = 1000225002,
  VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO = 1000244001,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES = 1000257000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES = 1000280000,
};

enum VkPhysicalDeviceType : std::uint32_t {
  VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
  VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
  VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
};

struct VkApplicationInfo {
  VkStructureType sType;
  const void* pNext;
  const char* pApplicationName;
  std::uint32_t applicationVersion;
  const char* pEngineName;
  std::uint32_t engineVersion;
  std::uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  const VkApplicationInfo* pApplicationInfo;
  std::uint32_t enabledLayerCount;
  const char* const* ppEnabledLayerNames;
  std::uint32_t enabledExtensionCount;
  const char* const* ppEnabledExtensionNames;
};

struct VkPhysicalDeviceProperties2 {
  VkStructureType sType;
  void* pNext;
  std::uint32_t apiVersion;
  std::uint32_t driverVersion;
  std::uint32_t vendorID;
  std::uint32_t deviceID;
  std::uint32_t deviceType;
  char deviceName[256];
  std::uint8_t pipelineCacheUUID[16];
  std::uint8_t rest[1024];
};

struct VkPhysicalDeviceFeatures2 {
  VkStructureType sType;
  void* pNext;
  VkBool32 features[55];
};

struct VkPhysicalDevice16BitStorageFeatures {
  VkStructureType sType;
  void* pNext;
  VkBool32 storageBuffer16BitAccess;
  VkBool32 uniformAndStorageBuffer16BitAccess;
  VkBool32 storagePushConstant16;
  VkBool32 storageInputOutput16;
};

struct VkPhysicalDeviceFloat16Int8FeaturesKHR {
  VkStructureType sType;
  void* pNext;
  VkBool32 shaderFloat16;
  VkBool32 shaderInt8;
};

struct VkPhysicalDevice8BitStorageFeatures {
  VkStructureType sType;
  void* pNext;
  VkBool32 storageBuffer8BitAccess;
  VkBool32 uniformAndStorageBuffer8BitAccess;
  VkBool32 storagePushConstant8;
};

struct VkPhysicalDeviceBufferDeviceAddressFeatures {
  VkStructureType sType;
  void* pNext;
  VkBool32 bufferDeviceAddress;
  VkBool32 bufferDeviceAddressCaptureReplay;
  VkBool32 bufferDeviceAddressMultiDevice;
};

struct VkPhysicalDeviceSubgroupSizeControlFeatures {
  VkStructureType sType;
  void* pNext;
  VkBool32 subgroupSizeControl;
  VkBool32 computeFullSubgroups;
};

struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
  VkStructureType sType;
  void* pNext;
  VkBool32 shaderIntegerDotProduct;
};

struct VkQueueFamilyProperties {
  VkFlags queueFlags;
  std::uint32_t queueCount;
  std::uint32_t timestampValidBits;
  std::uint32_t minImageTransferGranularity[3];
};

struct VkDeviceQueueCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t queueFamilyIndex;
  std::uint32_t queueCount;
  const float* pQueuePriorities;
};

struct VkDeviceCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t queueCreateInfoCount;
  const VkDeviceQueueCreateInfo* pQueueCreateInfos;
  std::uint32_t enabledLayerCount;
  const char* const* ppEnabledLayerNames;
  std::uint32_t enabledExtensionCount;
  const char* const* ppEnabledExtensionNames;
  const void* pEnabledFeatures;
};

struct VkMemoryType {
  VkFlags propertyFlags;
  std::uint32_t heapIndex;
};

struct VkMemoryHeap {
  VkDeviceSize size;
  VkFlags flags;
};

struct VkPhysicalDeviceMemoryProperties {
  std::uint32_t memoryTypeCount;
  VkMemoryType memoryTypes[32];
  std::uint32_t memoryHeapCount;
  VkMemoryHeap memoryHeaps[16];
};

struct VkBufferCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  VkDeviceSize size;
  VkFlags usage;
  std::uint32_t sharingMode;
  std::uint32_t queueFamilyIndexCount;
  const std::uint32_t* pQueueFamilyIndices;
};

struct VkMemoryRequirements {
  VkDeviceSize size;
  VkDeviceSize alignment;
  std::uint32_t memoryTypeBits;
};

struct VkMemoryAllocateFlagsInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t deviceMask;
};

struct VkMemoryAllocateInfo {
  VkStructureType sType;
  const void* pNext;
  VkDeviceSize allocationSize;
  std::uint32_t memoryTypeIndex;
};

struct VkBufferDeviceAddressInfo {
  VkStructureType sType;
  const void* pNext;
  VkBuffer buffer;
};

struct VkShaderModuleCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::size_t codeSize;
  const std::uint32_t* pCode;
};

struct VkPushConstantRange {
  VkFlags stageFlags;
  std::uint32_t offset;
  std::uint32_t size;
};

struct VkPipelineLayoutCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t setLayoutCount;
  const void* pSetLayouts;
  std::uint32_t pushConstantRangeCount;
  const VkPushConstantRange* pPushConstantRanges;
};

struct VkSpecializationMapEntry {
  std::uint32_t constantID;
  std::uint32_t offset;
  std::size_t size;
};

struct VkSpecializationInfo {
  std::uint32_t mapEntryCount;
  const VkSpecializationMapEntry* pMapEntries;
  std::size_t dataSize;
  const void* pData;
};

struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
  VkStructureType sType;
  void* pNext;
  std::uint32_t requiredSubgroupSize;
};

struct VkPipelineShaderStageCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t stage;
  VkShaderModule module;
  const char* pName;
  const VkSpecializationInfo* pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  VkPipelineShaderStageCreateInfo stage;
  VkPipelineLayout layout;
  VkPipeline basePipelineHandle;
  std::int32_t basePipelineIndex;
};

struct VkCommandPoolCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
  VkStructureType sType;
  const void* pNext;
  VkCommandPool commandPool;
  std::uint32_t level;
  std::uint32_t commandBufferCount;
};

struct VkCommandBufferBeginInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  const void* pInheritanceInfo;
};

struct VkMemoryBarrier {
  VkStructureType sType;
  const void* pNext;
  VkFlags srcAccessMask;
  VkFlags dstAccessMask;
};

struct VkSubmitInfo {
  VkStructureType sType;
  const void* pNext;
  std::uint32_t waitSemaphoreCount;
  const VkSemaphore* pWaitSemaphores;
  const VkFlags* pWaitDstStageMask;
  std::uint32_t commandBufferCount;
  const VkCommandBuffer* pCommandBuffers;
  std::uint32_t signalSemaphoreCount;
  const VkSemaphore* pSignalSemaphores;
};

struct VkFenceCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
};

struct VkBufferCopy {
  VkDeviceSize srcOffset;
  VkDeviceSize dstOffset;
  VkDeviceSize size;
};

using PFN_vkVoidFunction = void (*)(void);
using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction (*)(VkInstance, const char*);
using PFN_vkGetDeviceProcAddr = PFN_vkVoidFunction (*)(VkDevice, const char*);
using PFN_vkCreateInstance = std::int32_t (*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance = void (*)(VkInstance, const void*);
using PFN_vkEnumeratePhysicalDevices = std::int32_t (*)(VkInstance, std::uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties2 = void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties2*);
using PFN_vkGetPhysicalDeviceFeatures2 = void (*)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
using PFN_vkGetPhysicalDeviceMemoryProperties = void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void (*)(VkPhysicalDevice, std::uint32_t*, VkQueueFamilyProperties*);
using PFN_vkCreateDevice = std::int32_t (*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
using PFN_vkDestroyDevice = void (*)(VkDevice, const void*);
using PFN_vkGetDeviceQueue = void (*)(VkDevice, std::uint32_t, std::uint32_t, VkQueue*);
using PFN_vkCreateBuffer = std::int32_t (*)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
using PFN_vkDestroyBuffer = void (*)(VkDevice, VkBuffer, const void*);
using PFN_vkGetBufferMemoryRequirements = void (*)(VkDevice, VkBuffer, VkMemoryRequirements*);
using PFN_vkAllocateMemory = std::int32_t (*)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
using PFN_vkFreeMemory = void (*)(VkDevice, VkDeviceMemory, const void*);
using PFN_vkBindBufferMemory = std::int32_t (*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
using PFN_vkMapMemory = std::int32_t (*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
using PFN_vkUnmapMemory = void (*)(VkDevice, VkDeviceMemory);
using PFN_vkGetBufferDeviceAddress = VkDeviceAddress (*)(VkDevice, const VkBufferDeviceAddressInfo*);
using PFN_vkCreateShaderModule = std::int32_t (*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
using PFN_vkDestroyShaderModule = void (*)(VkDevice, VkShaderModule, const void*);
using PFN_vkCreatePipelineLayout = std::int32_t (*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
using PFN_vkDestroyPipelineLayout = void (*)(VkDevice, VkPipelineLayout, const void*);
using PFN_vkCreateComputePipelines = std::int32_t (*)(VkDevice, VkPipelineCache, std::uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
using PFN_vkDestroyPipeline = void (*)(VkDevice, VkPipeline, const void*);
using PFN_vkCreateCommandPool = std::int32_t (*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
using PFN_vkDestroyCommandPool = void (*)(VkDevice, VkCommandPool, const void*);
using PFN_vkResetCommandPool = std::int32_t (*)(VkDevice, VkCommandPool, VkFlags);
using PFN_vkAllocateCommandBuffers = std::int32_t (*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
using PFN_vkBeginCommandBuffer = std::int32_t (*)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
using PFN_vkEndCommandBuffer = std::int32_t (*)(VkCommandBuffer);
using PFN_vkCmdBindPipeline = void (*)(VkCommandBuffer, std::uint32_t, VkPipeline);
using PFN_vkCmdPushConstants = void (*)(VkCommandBuffer, VkPipelineLayout, VkFlags, std::uint32_t, std::uint32_t, const void*);
using PFN_vkCmdDispatch = void (*)(VkCommandBuffer, std::uint32_t, std::uint32_t, std::uint32_t);
using PFN_vkCmdPipelineBarrier = void (*)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, std::uint32_t, const VkMemoryBarrier*, std::uint32_t, const void*, std::uint32_t, const void*);
using PFN_vkCmdCopyBuffer = void (*)(VkCommandBuffer, VkBuffer, VkBuffer, std::uint32_t, const VkBufferCopy*);
using PFN_vkCmdFillBuffer = void (*)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, std::uint32_t);
using PFN_vkQueueSubmit = std::int32_t (*)(VkQueue, std::uint32_t, const VkSubmitInfo*, VkFence);
using PFN_vkQueueWaitIdle = std::int32_t (*)(VkQueue);
using PFN_vkCreateFence = std::int32_t (*)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
using PFN_vkDestroyFence = void (*)(VkDevice, VkFence, const void*);
using PFN_vkWaitForFences = std::int32_t (*)(VkDevice, std::uint32_t, const VkFence*, VkBool32, std::uint64_t);
using PFN_vkResetFences = std::int32_t (*)(VkDevice, std::uint32_t, const VkFence*);

#define VK_CHECK(call)                                                                  \
  do {                                                                                  \
    std::int32_t err__ = (call);                                                        \
    if (err__ != VK_SUCCESS) {                                                          \
      throw std::runtime_error(std::string("Vulkan error code: ") + std::to_string(err__)); \
    }                                                                                   \
  } while (0)

// --- Subsequence Draft Matcher (local-window + gated skip-1 resync) ---

class GpuDraftMatcher {
 public:
  template <typename T>
  void reset(const std::vector<T>& draft_ids) {
    draft_.clear();
    unigram_.clear();
    bigram_.clear();
    visited_.clear();
    cursor_ = 0;
    last_was_skip1_ = false;
    consec_zero_skip1_ = 0;
    backoff_steps_ = 0;
    if (draft_ids.empty()) return;
    draft_.reserve(draft_ids.size());
    for (const T& v : draft_ids) draft_.push_back(static_cast<std::int32_t>(v));
    visited_.assign(draft_.size(), 0);
    for (std::size_t i = 0; i < draft_.size(); ++i) {
      unigram_[draft_[i]].push_back(i);
      if (i > 0) {
        const std::uint64_t key =
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(draft_[i - 1])) << 32) |
            static_cast<std::uint64_t>(static_cast<std::uint32_t>(draft_[i]));
        bigram_[key].push_back(i);
      }
    }
  }

  bool empty() const noexcept { return draft_.empty(); }

  void advance(std::size_t accepted) noexcept {
    if (accepted > 0) {
      cursor_ = std::min(draft_.size(), cursor_ + accepted);
      last_was_skip1_ = false;
      consec_zero_skip1_ = 0;
    } else if (last_was_skip1_) {
      last_was_skip1_ = false;
      ++consec_zero_skip1_;
      if (consec_zero_skip1_ >= 2) {
        backoff_steps_ = 1;
        consec_zero_skip1_ = 0;
      }
    }
  }

  void observeNoDraft(std::int32_t prev_tok, bool has_prev, std::int32_t cur_tok) noexcept {
    if (draft_.size() < 2 || cursor_ >= draft_.size()) return;
    const std::size_t i = cursor_;
    const std::size_t win_end = std::min(draft_.size(), i + 6);
    std::size_t match_pos = draft_.size();
    if (has_prev) {
      for (std::size_t p = i; p < win_end; ++p) {
        if (p > 0 && draft_[p - 1] == prev_tok && draft_[p] == cur_tok && p + 1 < draft_.size()) {
          match_pos = p;
          break;
        }
      }
    }
    if (match_pos >= draft_.size()) {
      for (std::size_t p = i; p < win_end; ++p) {
        if (draft_[p] == cur_tok && p + 1 < draft_.size()) {
          match_pos = p;
          break;
        }
      }
    }
    if (match_pos < draft_.size()) {
      visited_[match_pos] = 1;
      cursor_ = match_pos + 1;
    } else {
      cursor_ = std::min(draft_.size(), i + 1);
    }
    last_was_skip1_ = false;
    consec_zero_skip1_ = 0;
    backoff_steps_ = 0;
  }

  template <typename StopFn, typename OutVec>
  bool propose(
      std::int32_t prev_tok,
      bool has_prev,
      std::int32_t cur_tok,
      std::size_t k_budget,
      bool allow_skip1,
      StopFn&& is_stop,
      OutVec& out_draft) {
    out_draft.clear();
    if (k_budget == 0 || draft_.size() < 2) return false;

    auto pickNearest = [&](const std::vector<std::size_t>& positions,
                           std::size_t max_fwd_dist,
                           bool allow_backward,
                           bool check_visited,
                           std::size_t max_bwd_dist = 0) -> std::size_t {
      auto it = std::lower_bound(positions.begin(), positions.end(), cursor_);
      for (auto fwd = it; fwd != positions.end(); ++fwd) {
        if (*fwd + 1 >= draft_.size()) break;
        if (max_fwd_dist > 0 && (*fwd - cursor_) > max_fwd_dist) break;
        if (check_visited && visited_[*fwd]) continue;
        return *fwd;
      }
      if (!allow_backward) return draft_.size();
      for (auto rev = it; rev != positions.begin();) {
        --rev;
        const std::size_t p = *rev;
        if (max_bwd_dist > 0 && (cursor_ - p) > max_bwd_dist) break;
        if (p + 1 >= draft_.size()) continue;
        if (check_visited && visited_[p]) continue;
        return p;
      }
      return draft_.size();
    };

    std::size_t match_pos = draft_.size();
    if (has_prev) {
      const std::uint64_t key =
          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(prev_tok)) << 32) |
          static_cast<std::uint64_t>(static_cast<std::uint32_t>(cur_tok));
      auto bit = bigram_.find(key);
      if (bit != bigram_.end()) {
        match_pos = pickNearest(bit->second, 32, false, false);
        if (match_pos >= draft_.size()) {
          match_pos = pickNearest(bit->second, 0, true, true);
        }
      }
    }
    if (match_pos >= draft_.size()) {
      auto uit = unigram_.find(cur_tok);
      if (uit != unigram_.end()) {
        match_pos = pickNearest(uit->second, 24, false, false);
        if (match_pos >= draft_.size()) {
          match_pos = pickNearest(uit->second, 0, false, true);
        }
        if (match_pos >= draft_.size()) {
          match_pos = pickNearest(uit->second, 0, true, true, 8);
        }
      }
    }

    if (match_pos + 1 < draft_.size()) {
      visited_[match_pos] = 1;
      cursor_ = match_pos + 1;
      last_was_skip1_ = false;
      consec_zero_skip1_ = 0;
      backoff_steps_ = 0;
    } else {
      if (!allow_skip1 || cursor_ >= draft_.size()) return false;
      if (backoff_steps_ > 0) {
        --backoff_steps_;
        last_was_skip1_ = false;
        cursor_ = std::min(draft_.size(), cursor_ + 1);
        return false;
      }
      if (cursor_ + 1 >= draft_.size()) return false;
      cursor_ = cursor_ + 1;
      last_was_skip1_ = true;
    }

    const std::size_t avail = std::min(k_budget, draft_.size() - cursor_);
    for (std::size_t d = 0; d < avail; ++d) {
      const auto dt = draft_[cursor_ + d];
      if (is_stop(dt)) break;
      out_draft.push_back(static_cast<typename OutVec::value_type>(dt));
    }
    if (out_draft.empty()) {
      last_was_skip1_ = false;
      return false;
    }
    return true;
  }

 private:
  std::vector<std::int32_t> draft_;
  std::unordered_map<std::int32_t, std::vector<std::size_t>> unigram_;
  std::unordered_map<std::uint64_t, std::vector<std::size_t>> bigram_;
  std::vector<std::uint8_t> visited_;
  std::size_t cursor_ = 0;
  bool last_was_skip1_ = false;
  int consec_zero_skip1_ = 0;
  int backoff_steps_ = 0;
};

// --- Vulkan Context & Buffer Abstraction ---

struct VkBuf {
  VkBuffer buf = VK_NULL_H;
  VkDeviceMemory mem = VK_NULL_H;
  VkDeviceAddress addr = 0;
  void* mapped = nullptr;
  std::size_t size = 0;
  bool host_visible = false;
};

struct VkPipe {
  VkPipelineLayout layout = VK_NULL_H;
  VkPipeline pipe = VK_NULL_H;
};

struct VulkanMoeHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t numLayers;
  std::uint32_t firstMoELayer;
  std::uint32_t numExperts;
  std::uint32_t topK;
  std::uint32_t hiddenSize;
  std::uint32_t moeInterSize;
  std::uint32_t bits;
  std::uint32_t blockSize;
  float routeScale;
  std::uint32_t flags;
  std::uint8_t reserved[12];
  std::uint64_t layerOffsets[504];
};
static_assert(sizeof(VulkanMoeHeader) == 4096, "VulkanMoeHeader must be 4096 bytes");

struct RepackedSlice {
  VkDeviceAddress q_addr = 0;
  VkDeviceAddress s_addr = 0;
};

struct DeviceLayer {
  VkDeviceAddress ln1 = 0;
  VkDeviceAddress ln2 = 0;
  VkDeviceAddress qn = 0;
  VkDeviceAddress kn = 0;
  RepackedSlice qkv;
  VkDeviceAddress qkv_bias = 0;
  RepackedSlice o;
  RepackedSlice gu;
  RepackedSlice d;
  int inter = 0;
  bool is_moe = false;
  VkDeviceAddress router_w = 0;
  VkDeviceAddress router_bias = 0;
  VkDeviceAddress moe_layer_addr = 0;
};

struct VulkanPrefixEntry {
  std::uint64_t hash = 0;
  std::vector<std::int32_t> prefixIds;
  int plen = 0;
  VkBuf kv_buf;
  VkDeviceAddress k_addr = 0;
  VkDeviceAddress v_addr = 0;
};

inline std::size_t alignUp64(std::size_t v) noexcept { return (v + 63) & ~std::size_t(63); }
inline std::size_t alignUp256(std::size_t v) noexcept { return (v + 255) & ~std::size_t(255); }

inline std::string toLower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

class VulkanContext {
 public:
  explicit VulkanContext(const std::string& device_filter) {
    lib_ = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib_) lib_ = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib_) throw std::runtime_error("Cannot load libvulkan.so");

    vkGetInstanceProcAddr_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib_, "vkGetInstanceProcAddr"));
    if (!vkGetInstanceProcAddr_) throw std::runtime_error("Missing vkGetInstanceProcAddr in libvulkan");
    auto vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr_(nullptr, "vkCreateInstance"));
    if (!vkCreateInstance) throw std::runtime_error("Missing vkCreateInstance");

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "hy-mt3-vulkan", 1, "hy-mt3", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst_));

    #define LOAD_I(fn) fn##_ = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr_(inst_, #fn)); \
      if (!fn##_) throw std::runtime_error("Missing Vulkan instance fn: " #fn)
    LOAD_I(vkDestroyInstance);
    LOAD_I(vkEnumeratePhysicalDevices);
    LOAD_I(vkGetPhysicalDeviceProperties2);
    LOAD_I(vkGetPhysicalDeviceFeatures2);
    LOAD_I(vkGetPhysicalDeviceMemoryProperties);
    LOAD_I(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_I(vkCreateDevice);
    LOAD_I(vkGetDeviceProcAddr);
    #undef LOAD_I

    std::uint32_t ndev = 0;
    VK_CHECK(vkEnumeratePhysicalDevices_(inst_, &ndev, nullptr));
    if (ndev == 0) throw std::runtime_error("No Vulkan physical devices found");
    std::vector<VkPhysicalDevice> devs(ndev);
    VK_CHECK(vkEnumeratePhysicalDevices_(inst_, &ndev, devs.data()));

    std::string filter = device_filter;
    if (filter.empty()) {
      if (const char* env = std::getenv("MTRAN_VULKAN_DEVICE")) filter = env;
    }

    int chosen = -1;
    if (!filter.empty()) {
      bool is_num = std::all_of(filter.begin(), filter.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
      if (is_num) {
        int idx = std::stoi(filter);
        if (idx >= 0 && idx < static_cast<int>(ndev)) chosen = idx;
      } else {
        std::string fl = toLower(filter);
        for (std::uint32_t i = 0; i < ndev; ++i) {
          VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, nullptr};
          vkGetPhysicalDeviceProperties2_(devs[i], &p2);
          std::string nm = toLower(p2.deviceName);
          if (nm.find(fl) != std::string::npos ||
              (fl == "radeon" && (nm.find("amd") != std::string::npos || nm.find("radv") != std::string::npos || p2.vendorID == 0x1002u)) ||
              (fl == "intel" && p2.vendorID == 0x8086u) ||
              (fl == "igpu" && p2.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)) {
            chosen = static_cast<int>(i);
            break;
          }
        }
      }
      if (chosen < 0) throw std::runtime_error("No Vulkan device matching filter: " + filter);
    } else {
      for (std::uint32_t i = 0; i < ndev; ++i) {
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, nullptr};
        vkGetPhysicalDeviceProperties2_(devs[i], &p2);
        if (p2.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
          chosen = static_cast<int>(i);
          break;
        }
      }
      if (chosen < 0) {
        throw std::runtime_error("No integrated GPU found (pass --device <index|name> to override)");
      }
    }

    pdev_ = devs[chosen];
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, nullptr};
    vkGetPhysicalDeviceProperties2_(pdev_, &p2);
    device_name_ = p2.deviceName;
    vendor_id_ = p2.vendorID;

    VkPhysicalDeviceShaderIntegerDotProductFeatures f_dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, nullptr};
    VkPhysicalDeviceSubgroupSizeControlFeatures f_sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, &f_dp};
    VkPhysicalDeviceBufferDeviceAddressFeatures f_bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &f_sg};
    VkPhysicalDevice8BitStorageFeatures f_8b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, &f_bda};
    VkPhysicalDeviceFloat16Int8FeaturesKHR f_16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT16_INT8_FEATURES_KHR, &f_8b};
    VkPhysicalDevice16BitStorageFeatures f_s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, &f_16};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f_s16};
    vkGetPhysicalDeviceFeatures2_(pdev_, &f2);
    has_dp4a_ = (f_dp.shaderIntegerDotProduct != 0);

    if (!f_bda.bufferDeviceAddress || !f_16.shaderFloat16 || !f_s16.storageBuffer16BitAccess ||
        !f_sg.subgroupSizeControl) {
      throw std::runtime_error("Selected Vulkan GPU lacks required Vulkan 1.3 compute features on " + device_name_);
    }

    std::uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties_(pdev_, &qf_cnt, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
    vkGetPhysicalDeviceQueueFamilyProperties_(pdev_, &qf_cnt, qfs.data());
    qf_idx_ = UINT32_MAX;
    for (std::uint32_t i = 0; i < qf_cnt; ++i) {
      if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        qf_idx_ = i;
        break;
      }
    }
    if (qf_idx_ == UINT32_MAX) throw std::runtime_error("No compute queue family on " + device_name_);

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qf_idx_, 1, &qprio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
    VK_CHECK(vkCreateDevice_(pdev_, &dci, nullptr, &dev_));

    #define LOAD_D(fn) fn##_ = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr_(dev_, #fn)); \
      if (!fn##_) throw std::runtime_error("Missing Vulkan device fn: " #fn)
    LOAD_D(vkDestroyDevice);
    LOAD_D(vkGetDeviceQueue);
    LOAD_D(vkCreateBuffer);
    LOAD_D(vkDestroyBuffer);
    LOAD_D(vkGetBufferMemoryRequirements);
    LOAD_D(vkAllocateMemory);
    LOAD_D(vkFreeMemory);
    LOAD_D(vkBindBufferMemory);
    LOAD_D(vkMapMemory);
    LOAD_D(vkUnmapMemory);
    LOAD_D(vkGetBufferDeviceAddress);
    LOAD_D(vkCreateShaderModule);
    LOAD_D(vkDestroyShaderModule);
    LOAD_D(vkCreatePipelineLayout);
    LOAD_D(vkDestroyPipelineLayout);
    LOAD_D(vkCreateComputePipelines);
    LOAD_D(vkDestroyPipeline);
    LOAD_D(vkCreateCommandPool);
    LOAD_D(vkDestroyCommandPool);
    LOAD_D(vkResetCommandPool);
    LOAD_D(vkAllocateCommandBuffers);
    LOAD_D(vkBeginCommandBuffer);
    LOAD_D(vkEndCommandBuffer);
    LOAD_D(vkCmdBindPipeline);
    LOAD_D(vkCmdPushConstants);
    LOAD_D(vkCmdDispatch);
    LOAD_D(vkCmdPipelineBarrier);
    LOAD_D(vkCmdCopyBuffer);
    LOAD_D(vkCmdFillBuffer);
    LOAD_D(vkQueueSubmit);
    LOAD_D(vkQueueWaitIdle);
    LOAD_D(vkCreateFence);
    LOAD_D(vkDestroyFence);
    LOAD_D(vkWaitForFences);
    LOAD_D(vkResetFences);
    #undef LOAD_D

    vkGetDeviceQueue_(dev_, qf_idx_, 0, &queue_);
    vkGetPhysicalDeviceMemoryProperties_(pdev_, &mem_props_);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf_idx_};
    VK_CHECK(vkCreateCommandPool_(dev_, &cpci, nullptr, &cmd_pool_));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                     cmd_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK_CHECK(vkAllocateCommandBuffers_(dev_, &cbai, &cmd_buf_));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    VK_CHECK(vkCreateFence_(dev_, &fci, nullptr, &fence_));
  }

  ~VulkanContext() {
    if (dev_) vkQueueWaitIdle_(queue_);
    if (fence_) vkDestroyFence_(dev_, fence_, nullptr);
    if (cmd_pool_) vkDestroyCommandPool_(dev_, cmd_pool_, nullptr);
    if (dev_) vkDestroyDevice_(dev_, nullptr);
    if (inst_) vkDestroyInstance_(inst_, nullptr);
    if (lib_) dlclose(lib_);
  }

  VulkanContext(const VulkanContext&) = delete;
  VulkanContext& operator=(const VulkanContext&) = delete;

  const std::string& deviceName() const noexcept { return device_name_; }
  std::uint32_t vendorId() const noexcept { return vendor_id_; }
  bool hasDp4a() const noexcept { return has_dp4a_; }

  int findMemoryType(std::uint32_t bits, VkMemoryPropertyFlags req) const noexcept {
    for (std::uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) && (mem_props_.memoryTypes[i].propertyFlags & req) == req) {
        return static_cast<int>(i);
      }
    }
    return -1;
  }

  VkBuf createBuffer(std::size_t size, bool map_host = true, bool prefer_device_only = false) {
    VkBuf out;
    out.size = std::max<std::size_t>(size, 64);
    VkBufferCreateInfo bci{
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, out.size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        0, 0, nullptr};
    VK_CHECK(vkCreateBuffer_(dev_, &bci, nullptr, &out.buf));

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements_(dev_, out.buf, &mr);

    std::vector<int> candidates;
    auto addCand = [&](VkMemoryPropertyFlags req) {
      for (std::uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i)) && (mem_props_.memoryTypes[i].propertyFlags & req) == req) {
          if (std::find(candidates.begin(), candidates.end(), static_cast<int>(i)) == candidates.end()) {
            candidates.push_back(static_cast<int>(i));
          }
        }
      }
    };
    if (prefer_device_only) {
      addCand(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    // Unified RAM fast path: DEVICE_LOCAL + HOST_VISIBLE + HOST_COHERENT + HOST_CACHED (Intel ANV)
    addCand(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    // Unified RAM path: DEVICE_LOCAL + HOST_VISIBLE + HOST_COHERENT (AMD RADV)
    addCand(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!prefer_device_only) {
      addCand(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
              VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
      addCand(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    addCand(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (candidates.empty()) {
      vkDestroyBuffer_(dev_, out.buf, nullptr);
      throw std::runtime_error("No compatible Vulkan memory type");
    }

    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                  VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    int mt = -1;
    std::int32_t alloc_err = -1;
    for (int cand : candidates) {
      VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, static_cast<std::uint32_t>(cand)};
      alloc_err = vkAllocateMemory_(dev_, &mai, nullptr, &out.mem);
      if (alloc_err == VK_SUCCESS) {
        mt = cand;
        break;
      }
    }
    if (mt < 0) {
      vkDestroyBuffer_(dev_, out.buf, nullptr);
      throw std::runtime_error(std::string("Vulkan error code: ") + std::to_string(alloc_err));
    }
    VK_CHECK(vkBindBufferMemory_(dev_, out.buf, out.mem, 0));

    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, out.buf};
    out.addr = vkGetBufferDeviceAddress_(dev_, &bdai);
    out.host_visible = (mem_props_.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    if (map_host && out.host_visible) {
      VK_CHECK(vkMapMemory_(dev_, out.mem, 0, mr.size, 0, &out.mapped));
    }
    return out;
  }

  void destroyBuffer(VkBuf& b) noexcept {
    if (!dev_) return;
    if (b.mapped) {
      vkUnmapMemory_(dev_, b.mem);
      b.mapped = nullptr;
    }
    if (b.buf) {
      vkDestroyBuffer_(dev_, b.buf, nullptr);
      b.buf = VK_NULL_H;
    }
    if (b.mem) {
      vkFreeMemory_(dev_, b.mem, nullptr);
      b.mem = VK_NULL_H;
    }
    b.addr = 0;
    b.size = 0;
    b.host_visible = false;
  }

  void uploadBuffer(VkBuf& dst, const void* src, std::size_t bytes, std::size_t dst_off = 0) {
    if (bytes == 0) return;
    if (dst.mapped) {
      std::memcpy(static_cast<std::uint8_t*>(dst.mapped) + dst_off, src, bytes);
      return;
    }
    if (dst.host_visible) {
      void* p = nullptr;
      VK_CHECK(vkMapMemory_(dev_, dst.mem, dst_off, bytes, 0, &p));
      std::memcpy(p, src, bytes);
      vkUnmapMemory_(dev_, dst.mem);
      return;
    }
    VkBuf stg = createBuffer(bytes, true, false);
    std::memcpy(stg.mapped, src, bytes);
    beginCmd();
    VkBufferCopy cpy{0, dst_off, bytes};
    vkCmdCopyBuffer_(cmd_buf_, stg.buf, dst.buf, 1, &cpy);
    submitAndWait();
    destroyBuffer(stg);
  }

  void fillZero(VkBuf& dst, std::size_t bytes) {
    if (bytes == 0) return;
    if (dst.mapped) {
      std::memset(dst.mapped, 0, bytes);
      return;
    }
    beginCmd();
    vkCmdFillBuffer_(cmd_buf_, dst.buf, 0, bytes, 0);
    submitAndWait();
  }

  VkShaderModule createShaderModule(const std::uint32_t* code, std::size_t byte_size) {
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, byte_size, code};
    VkShaderModule sm = VK_NULL_H;
    VK_CHECK(vkCreateShaderModule_(dev_, &smci, nullptr, &sm));
    return sm;
  }

  void destroyShaderModule(VkShaderModule sm) noexcept {
    if (dev_ && sm) vkDestroyShaderModule_(dev_, sm, nullptr);
  }

  VkPipe createPipeline(VkShaderModule sm, std::uint32_t push_const_size,
                        const VkSpecializationInfo* spec = nullptr,
                        std::uint32_t req_sg_size = 32u) {
    VkPipe p;
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_const_size};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                    0, nullptr, 1, &pcr};
    VK_CHECK(vkCreatePipelineLayout_(dev_, &plci, nullptr, &p.layout));

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, req_sg_size};
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &rss,
                  VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                  VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", spec};
    cpci.layout = p.layout;
    VK_CHECK(vkCreateComputePipelines_(dev_, VK_NULL_H, 1, &cpci, nullptr, &p.pipe));
    return p;
  }

  void destroyPipeline(VkPipe& p) noexcept {
    if (!dev_) return;
    if (p.pipe) { vkDestroyPipeline_(dev_, p.pipe, nullptr); p.pipe = VK_NULL_H; }
    if (p.layout) { vkDestroyPipelineLayout_(dev_, p.layout, nullptr); p.layout = VK_NULL_H; }
  }

  void beginCmd() {
    VK_CHECK(vkResetCommandPool_(dev_, cmd_pool_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    VK_CHECK(vkBeginCommandBuffer_(cmd_buf_, &bi));
  }

  void barrierCompute() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier_(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  void barrierTransferToCompute() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier_(cmd_buf_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  void dispatch(const VkPipe& pipe, const void* pc_data, std::uint32_t pc_size,
                std::uint32_t gx, std::uint32_t gy = 1, std::uint32_t gz = 1) {
    vkCmdBindPipeline_(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
    vkCmdPushConstants_(cmd_buf_, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc_data);
    vkCmdDispatch_(cmd_buf_, gx, gy, gz);
  }

  void copyBuffer(VkBuffer src, VkBuffer dst, std::uint32_t count, const VkBufferCopy* regions) {
    vkCmdCopyBuffer_(cmd_buf_, src, dst, count, regions);
  }

  void submitAndWait() {
    VK_CHECK(vkEndCommandBuffer_(cmd_buf_));
    VK_CHECK(vkResetFences_(dev_, 1, &fence_));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_buf_, 0, nullptr};
    VK_CHECK(vkQueueSubmit_(queue_, 1, &si, fence_));
    VK_CHECK(vkWaitForFences_(dev_, 1, &fence_, VK_TRUE, UINT64_MAX));
  }

 private:
  void* lib_ = nullptr;
  VkInstance inst_ = nullptr;
  VkPhysicalDevice pdev_ = nullptr;
  VkDevice dev_ = nullptr;
  VkQueue queue_ = nullptr;
  std::uint32_t qf_idx_ = 0;
  std::uint32_t vendor_id_ = 0;
  bool has_dp4a_ = false;
  std::string device_name_;
  VkPhysicalDeviceMemoryProperties mem_props_{};
  VkCommandPool cmd_pool_ = VK_NULL_H;
  VkCommandBuffer cmd_buf_ = nullptr;
  VkFence fence_ = VK_NULL_H;

  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr_ = nullptr;
  PFN_vkDestroyInstance vkDestroyInstance_ = nullptr;
  PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices_ = nullptr;
  PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2_ = nullptr;
  PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2_ = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties_ = nullptr;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties_ = nullptr;
  PFN_vkCreateDevice vkCreateDevice_ = nullptr;
  PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr_ = nullptr;
  PFN_vkDestroyDevice vkDestroyDevice_ = nullptr;
  PFN_vkGetDeviceQueue vkGetDeviceQueue_ = nullptr;
  PFN_vkCreateBuffer vkCreateBuffer_ = nullptr;
  PFN_vkDestroyBuffer vkDestroyBuffer_ = nullptr;
  PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements_ = nullptr;
  PFN_vkAllocateMemory vkAllocateMemory_ = nullptr;
  PFN_vkFreeMemory vkFreeMemory_ = nullptr;
  PFN_vkBindBufferMemory vkBindBufferMemory_ = nullptr;
  PFN_vkMapMemory vkMapMemory_ = nullptr;
  PFN_vkUnmapMemory vkUnmapMemory_ = nullptr;
  PFN_vkGetBufferDeviceAddress vkGetBufferDeviceAddress_ = nullptr;
  PFN_vkCreateShaderModule vkCreateShaderModule_ = nullptr;
  PFN_vkDestroyShaderModule vkDestroyShaderModule_ = nullptr;
  PFN_vkCreatePipelineLayout vkCreatePipelineLayout_ = nullptr;
  PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout_ = nullptr;
  PFN_vkCreateComputePipelines vkCreateComputePipelines_ = nullptr;
  PFN_vkDestroyPipeline vkDestroyPipeline_ = nullptr;
  PFN_vkCreateCommandPool vkCreateCommandPool_ = nullptr;
  PFN_vkDestroyCommandPool vkDestroyCommandPool_ = nullptr;
  PFN_vkResetCommandPool vkResetCommandPool_ = nullptr;
  PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers_ = nullptr;
  PFN_vkBeginCommandBuffer vkBeginCommandBuffer_ = nullptr;
  PFN_vkEndCommandBuffer vkEndCommandBuffer_ = nullptr;
  PFN_vkCmdBindPipeline vkCmdBindPipeline_ = nullptr;
  PFN_vkCmdPushConstants vkCmdPushConstants_ = nullptr;
  PFN_vkCmdDispatch vkCmdDispatch_ = nullptr;
  PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier_ = nullptr;
  PFN_vkCmdCopyBuffer vkCmdCopyBuffer_ = nullptr;
  PFN_vkCmdFillBuffer vkCmdFillBuffer_ = nullptr;
  PFN_vkQueueSubmit vkQueueSubmit_ = nullptr;
  PFN_vkQueueWaitIdle vkQueueWaitIdle_ = nullptr;
  PFN_vkCreateFence vkCreateFence_ = nullptr;
  PFN_vkDestroyFence vkDestroyFence_ = nullptr;
  PFN_vkWaitForFences vkWaitForFences_ = nullptr;
  PFN_vkResetFences vkResetFences_ = nullptr;
};

// --- Push Constant Structs (exact std430 match to shaders) ---

struct PcRepackQ {
  std::uint64_t src_q, src_s, dst_q, dst_s;
  std::uint32_t N, K;
  float sc_mult;
};
struct PcGatherRepackSl {
  std::uint64_t lm_rep_q4, lm_rep_s, shortlist_addr, dst_q4, dst_s;
  std::uint32_t count, H;
};
struct PcGatherEmbQ4 {
  std::uint64_t emb_q4, emb_scales, input_ids, out_addr, ctrl_addr;
  std::uint32_t H, V, M;
  float residual_scale;
};
struct PcRmsNorm {
  std::uint64_t x_addr, w_addr, out_addr, ctrl_addr;
  std::uint32_t H;
  float eps;
};
struct PcSkipRmsNorm {
  std::uint64_t residual_addr, branch_addr, w_addr, normed_addr, ctrl_addr;
  std::uint32_t H;
  float eps;
};
struct PcQ4Gemv {
  std::uint64_t x_addr, w_q4_addr, w_scales_addr, bias_addr, out_addr, ctrl_addr;
  std::uint32_t N, K;
};
struct PcQ4Gemm {
  std::uint64_t x_addr, w_q4_addr, w_scales_addr, bias_addr, out_addr, ctrl_addr;
  std::uint32_t M, N, K;
};
struct PcQuantQ8Repack {
  std::uint64_t x_addr, xq_addr, xs_addr, xm_addr, ctrl_addr;
  std::uint32_t M, K;
};
struct PcQ4GemmDp4a {
  std::uint64_t xq_addr, xs_addr, xm_addr, w_q4_addr, w_scales_addr, bias_addr, out_addr, ctrl_addr;
  std::uint32_t M, N, K;
};
struct PcRopeQkNormKv {
  std::uint64_t qkv_addr, pos_ids_addr, cos_addr, sin_addr, qw_addr, kw_addr;
  std::uint64_t slot_ids_addr, kv_wpos_addr, slot_pref_len_addr;
  std::uint64_t q_out_addr, k_slab_addr, v_slab_addr, ctrl_addr;
  std::uint32_t layer_idx, num_layers, num_q_heads, num_kv_heads, head_dim, kv_seq_cap;
  float eps;
  std::uint32_t qk_norm_before_rope, M;
};
struct PcGqaAttn {
  std::uint64_t q_in_addr, k_slab_addr, v_slab_addr;
  std::uint64_t pref_k_ptrs_addr, pref_v_ptrs_addr, slot_pref_len_addr;
  std::uint64_t slot_ids_addr, kv_wpos_addr, attn_out_addr;
  std::uint64_t split_m_addr, split_l_addr, split_o_addr, ctrl_addr;
  std::uint32_t layer_idx, num_layers, M, num_q_heads, num_kv_heads, kv_seq_cap, head_dim, num_splits;
};
struct PcGqaReduce {
  std::uint64_t split_m_addr, split_l_addr, split_o_addr, attn_out_addr, ctrl_addr;
  std::uint32_t M, num_q_heads, head_dim, num_splits;
};
struct PcSwiglu {
  std::uint64_t gu_addr, out_addr, ctrl_addr;
  std::uint32_t inter, M;
};
struct PcMoeRouter {
  std::uint64_t hidden_addr, router_w_addr, router_bias_addr, out_experts_addr, out_weights_addr, ctrl_addr;
  std::uint32_t M, H, E, top_k;
  float route_scale, topk_threshold;
  std::uint32_t min_topk;
};
struct PcMoeSchedule {
  std::uint64_t top_exp_addr, top_w_addr, tile_exp_addr, tile_m0_addr, tile_cnt_addr, out_num_tiles_addr;
  std::uint64_t sorted_tok_addr, sorted_w_addr, tok_assign_cnt_addr, tok_assign_pos_addr, ctrl_addr;
  std::uint32_t num_assign, E, top_k, M;
};
struct PcMoeGu {
  std::uint64_t hidden_addr, layer_base_addr, expert_stride, gate_q_bytes, gate_bytes, up_q_bytes;
  std::uint64_t tile_exp_addr, tile_m0_addr, tile_cnt_addr, num_tiles_addr, sorted_tok_addr, moe_act_h_addr, ctrl_addr;
  std::uint32_t H, moe_i;
};
struct PcMoeDown {
  std::uint64_t moe_act_h_addr, layer_base_addr, expert_stride, down_off, down_q_bytes;
  std::uint64_t tile_exp_addr, tile_m0_addr, tile_cnt_addr, num_tiles_addr, sorted_w_addr, moe_tmp_addr, ctrl_addr;
  std::uint32_t H, moe_i;
};
struct PcMoeReduceSkip {
  std::uint64_t residual_addr, branch_addr, moe_tmp_addr, tok_assign_cnt_addr, tok_assign_pos_addr;
  std::uint64_t w_addr, normed_addr, ctrl_addr;
  std::uint32_t H, top_k;
  float eps;
};
struct PcMarkPen {
  std::uint64_t ids_addr, slots_addr, pen_bits_addr;
  std::uint32_t count, V, pen_words_per_slot;
};
struct PcGatherRows {
  std::uint64_t src_addr, indices_addr, dst_addr, ctrl_addr;
  std::uint32_t num_lm, H;
};
struct PcLmGemv {
  std::uint64_t x_addr, lm_q4_addr, lm_scales_addr;
  std::uint64_t shortlist_addr, pen_bits_slot_addr, extra_pen_addr, draft_logit_out_addr;
  std::uint64_t stage_vals_addr, stage_keys_addr, stage_exps_addr, ctrl_addr;
  std::uint32_t ex_cnt;
  float rep_penalty;
  std::uint32_t count, H;
  std::int32_t draft_check_tok;
};
struct PcLmGemm {
  std::uint64_t x_addr, lm_q4_addr, lm_scales_addr;
  std::uint64_t shortlist_addr, pen_bits_addr, lm_slots_addr;
  std::uint64_t extra_pen_ids_addr, extra_pen_offs_addr, extra_pen_cnts_addr;
  std::uint64_t draft_check_toks_addr, draft_logits_out_addr, stage_vals_addr, stage_keys_addr, stage_exps_addr, ctrl_addr;
  float rep_penalty;
  std::uint32_t M_lm, count, H, pen_words_per_slot;
};
struct PcLmGemmDp4a {
  std::uint64_t xq_addr, xs_addr, xm_addr, lm_q4_addr, lm_scales_addr;
  std::uint64_t shortlist_addr, pen_bits_addr, lm_slots_addr;
  std::uint64_t extra_pen_ids_addr, extra_pen_offs_addr, extra_pen_cnts_addr;
  std::uint64_t draft_check_toks_addr, draft_logits_out_addr, stage_vals_addr, stage_keys_addr, stage_exps_addr, ctrl_addr;
  float rep_penalty;
  std::uint32_t M_lm, count, H, pen_words_per_slot;
};
struct PcArgmax2 {
  std::uint64_t stage_vals_addr, stage_keys_addr, stage_exps_addr, shortlist_addr;
  std::uint64_t out_tokens_addr, out_best_logits_addr, out_max_probs_addr, ctrl_addr;
  std::uint32_t nchunks, M;
};
struct PcStepPrep {
  std::uint64_t state_addr, in_ids_addr, pos_ids_addr, slot_ids_addr, kv_wpos_addr, lm_slots_addr, ctrl_addr;
  std::uint32_t kv_seq_cap;
};
struct PcStepFinish {
  std::uint64_t state_addr, next_tokens_addr, pen_bits_addr, ctrl_addr;
};

// --- Vulkan LLM Engine ---

class VulkanLlmEngine {
 public:
  explicit VulkanLlmEngine(const std::string& modelDir, const std::string& deviceFilter)
      : vk_(deviceFilter) {
    initPipelines();

    const std::string dir = resolveModelDir(modelDir);
    manifest_ = loadManifest(dir);
    cfg_ = manifest_.config;
    const bool moe_arch = isMoeArch(cfg_.arch) || cfg_.numExperts > 0;
    if (cfg_.arch != "hunyuan-dense" && !moe_arch) {
      throw std::runtime_error("vulkan_llm unsupported arch=" + cfg_.arch);
    }
    if (cfg_.headDim != 128 || (cfg_.numAttentionHeads / std::max(1, cfg_.numKeyValueHeads)) > 8) {
      throw std::runtime_error("vulkan_llm requires headDim==128 and GQA group_size<=8");
    }

    mapped_.open(dir + "/model.onnx.data");
    const std::size_t data_bytes = mapped_.size();

    auto getSlice = [&](const std::string& name) -> const TensorSlice& {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) throw std::runtime_error("Missing tensor in manifest: " + name);
      if (it->second.offset + it->second.length > data_bytes) {
        throw std::runtime_error("Tensor out of bounds: " + name);
      }
      return it->second;
    };
    auto getOptSlice = [&](const std::string& name) -> const TensorSlice* {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) return nullptr;
      if (it->second.offset + it->second.length > data_bytes) {
        throw std::runtime_error("Tensor out of bounds: " + name);
      }
      return &it->second;
    };

    // Scan residual branch scales (o_scales / d_scales) to guard FP16 dynamic range on extreme fixtures
    float max_od_scale = 0.0f;
    const bool full_scale_scan = (data_bytes <= 16u * 1024u * 1024u);
    auto checkScales = [&](const TensorSlice& ts) {
      const float* fp = reinterpret_cast<const float*>(mapped_.data() + ts.offset);
      const std::size_t n = ts.length / sizeof(float);
      const std::size_t stride = full_scale_scan ? 1 : std::max<std::size_t>(1, n / 256);
      for (std::size_t k = 0; k < n; k += stride) {
        max_od_scale = std::max(max_od_scale, std::fabs(fp[k]));
      }
    };
    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      const std::string p = "l" + std::to_string(i) + "_";
      checkScales(getSlice(p + "o_scales"));
      checkScales(getSlice(p + "d_scales"));
    }
    if (max_od_scale > 0.5f) {
      float pow2 = 256.0f;
      while (pow2 < max_od_scale * 256.0f) pow2 *= 2.0f;
      residual_inv_scale_ = 1.0f / pow2;
    }

    // Build compact FP16 misc host buffer (norms, biases, cos/sin, emb_scales, router weights)
    std::vector<std::uint16_t> fp16_misc_host;
    auto allocFp16 = [&](const TensorSlice& ts, float mult = 1.0f) -> std::size_t {
      const std::size_t elems = ts.length / sizeof(float);
      const std::size_t off_bytes = fp16_misc_host.size() * sizeof(std::uint16_t);
      const float* src = reinterpret_cast<const float*>(mapped_.data() + ts.offset);
      fp16_misc_host.reserve(fp16_misc_host.size() + elems + 32);
      for (std::size_t k = 0; k < elems; ++k) {
        fp16_misc_host.push_back(fp32ToFp16(src[k] * mult));
      }
      while ((fp16_misc_host.size() * sizeof(std::uint16_t)) % 64 != 0) fp16_misc_host.push_back(0);
      return off_bytes;
    };

    const std::size_t emb_s_off = allocFp16(getSlice("emb_scales"), residual_inv_scale_);
    const std::size_t cos_off = allocFp16(getSlice("cos_cache"));
    const std::size_t sin_off = allocFp16(getSlice("sin_cache"));
    const std::size_t final_ln_off = allocFp16(getSlice("final_ln"));

    // Upload emb_q4 directly to DEVICE_LOCAL buffer
    const auto& emb_q4_sl = getSlice("emb_q4");
    emb_q4_buf_ = vk_.createBuffer(emb_q4_sl.length, false, true);
    vk_.uploadBuffer(emb_q4_buf_, mapped_.data() + emb_q4_sl.offset, emb_q4_sl.length);
    d_emb_q4_ = emb_q4_buf_.addr;

    // Upload raw model.onnx.data temporarily for fast GPU repack, then free immediately
    VkBuf raw_weights = vk_.createBuffer(data_bytes, true, false);
    vk_.uploadBuffer(raw_weights, mapped_.data(), data_bytes);

    struct RepackJob {
      std::uint64_t src_q_off, src_s_off, dst_q_off, dst_s_off;
      std::uint32_t N, K;
      float sc_mult;
    };
    std::vector<RepackJob> repack_jobs;
    std::size_t repack_q_bytes = 0;
    std::size_t repack_s_bytes = 0;

    struct LayerMiscOffs {
      std::size_t ln1, ln2, qn, kn, qkv_bias, router_w, router_bias;
      bool has_qkv_bias = false, has_router = false, has_router_bias = false;
      std::size_t qkv_q_off, qkv_s_off, o_q_off, o_s_off, gu_q_off, gu_s_off, d_q_off, d_s_off;
    };
    std::vector<LayerMiscOffs> l_offs(cfg_.numHiddenLayers);

    auto allocRepackQ4 = [&](const TensorSlice& q_sl, const TensorSlice& s_sl, int N, int K, float sc_mult,
                             std::size_t& out_q_off, std::size_t& out_s_off) {
      if ((K & 63) != 0) throw std::runtime_error("Repack requires K multiple of 64");
      const std::size_t n_tiles = static_cast<std::size_t>((N + 15) / 16);
      const std::size_t nb = static_cast<std::size_t>(K / 64);
      const std::size_t q_sz = alignUp256(n_tiles * nb * 32 * 16);
      const std::size_t s_sz = alignUp256(n_tiles * nb * 16 * 2);
      out_q_off = repack_q_bytes;
      out_s_off = repack_s_bytes;
      repack_jobs.push_back(RepackJob{
          q_sl.offset, s_sl.offset, out_q_off, out_s_off,
          static_cast<std::uint32_t>(N), static_cast<std::uint32_t>(K), sc_mult});
      repack_q_bytes += q_sz;
      repack_s_bytes += s_sz;
    };

    const int H = cfg_.hiddenSize;
    const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
    const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
    const int qkv_dim = q_dim + 2 * kv_dim;

    std::size_t lm_q_off = 0, lm_s_off = 0;
    allocRepackQ4(getSlice("lm_head_q4"), getSlice("lm_head_scales"), cfg_.vocabSize, H, 1.0f, lm_q_off, lm_s_off);

    const std::string moe_path = dir + "/experts.mtran.bin";
    const bool has_moe_file = moe_arch && std::filesystem::exists(moe_path);
    int moe_fd = -1;
    if (has_moe_file) {
      moe_fd = ::open(moe_path.c_str(), O_RDONLY);
      if (moe_fd < 0) throw std::runtime_error("Cannot open " + moe_path);
      if (!readExactFd(moe_fd, &moe_hdr_, sizeof(VulkanMoeHeader))) {
        ::close(moe_fd);
        throw std::runtime_error("Invalid experts.mtran.bin header");
      }
      if (std::memcmp(moe_hdr_.magic, "MTMOE001", 8) != 0 || moe_hdr_.version != 1) {
        ::close(moe_fd);
        throw std::runtime_error("Invalid MTMOE001 header");
      }
      has_moe_ = true;
    }

    layers_.resize(cfg_.numHiddenLayers);
    max_inter_ = cfg_.intermediateSize;
    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      const std::string p = "l" + std::to_string(i) + "_";
      auto& ly = layers_[i];
      auto& lo = l_offs[i];
      lo.ln1 = allocFp16(getSlice(p + "ln1"));
      lo.ln2 = allocFp16(getSlice(p + "ln2"));
      lo.qn = allocFp16(getSlice(p + "qn"));
      lo.kn = allocFp16(getSlice(p + "kn"));
      if (const TensorSlice* qb = getOptSlice(p + "qkv_bias")) {
        lo.has_qkv_bias = true;
        lo.qkv_bias = allocFp16(*qb);
      }

      const auto& gu_q = getSlice(p + "gu_q4");
      ly.inter = (!gu_q.dims.empty()) ? static_cast<int>(gu_q.dims[0] / 2) : cfg_.intermediateSize;
      max_inter_ = std::max(max_inter_, ly.inter);

      allocRepackQ4(getSlice(p + "qkv_q4"), getSlice(p + "qkv_scales"), qkv_dim, H, 1.0f, lo.qkv_q_off, lo.qkv_s_off);
      allocRepackQ4(getSlice(p + "o_q4"), getSlice(p + "o_scales"), H, q_dim, residual_inv_scale_, lo.o_q_off, lo.o_s_off);
      allocRepackQ4(gu_q, getSlice(p + "gu_scales"), 2 * ly.inter, H, 1.0f, lo.gu_q_off, lo.gu_s_off);
      allocRepackQ4(getSlice(p + "d_q4"), getSlice(p + "d_scales"), H, ly.inter, residual_inv_scale_, lo.d_q_off, lo.d_s_off);

      if (has_moe_ && i >= cfg_.firstMoeLayer &&
          static_cast<std::uint32_t>(i) < moe_hdr_.numLayers && moe_hdr_.layerOffsets[i] != 0) {
        if (const TensorSlice* rw = getOptSlice(p + "router_w")) {
          ly.is_moe = true;
          lo.has_router = true;
          lo.router_w = allocFp16(*rw);
          if (const TensorSlice* rb = getOptSlice(p + "router_bias")) {
            lo.has_router_bias = true;
            lo.router_bias = allocFp16(*rb);
          }
        }
      }
    }
    mapped_.close();

    fp16_misc_buf_ = vk_.createBuffer(std::max<std::size_t>(fp16_misc_host.size() * 2, 256), false, true);
    vk_.uploadBuffer(fp16_misc_buf_, fp16_misc_host.data(), fp16_misc_host.size() * 2);
    fp16_misc_host.clear();
    fp16_misc_host.shrink_to_fit();

    d_emb_s_ = fp16_misc_buf_.addr + emb_s_off;
    d_cos_ = fp16_misc_buf_.addr + cos_off;
    d_sin_ = fp16_misc_buf_.addr + sin_off;
    d_final_ln_ = fp16_misc_buf_.addr + final_ln_off;

    repacked_q4_buf_ = vk_.createBuffer(repack_q_bytes, false, true);
    repacked_s_buf_ = vk_.createBuffer(repack_s_bytes, false, true);

    vk_.beginCmd();
    for (const auto& rj : repack_jobs) {
      PcRepackQ rpc{
          raw_weights.addr + rj.src_q_off,
          raw_weights.addr + rj.src_s_off,
          repacked_q4_buf_.addr + rj.dst_q_off,
          repacked_s_buf_.addr + rj.dst_s_off,
          rj.N, rj.K, rj.sc_mult};
      vk_.dispatch(p_repack_q4_f32_, &rpc, sizeof(rpc), (rj.N + 15u) / 16u, rj.K / 64u);
    }
    vk_.submitAndWait();
    vk_.destroyBuffer(raw_weights);

    lm_rep_q4_ = repacked_q4_buf_.addr + lm_q_off;
    lm_rep_s_ = repacked_s_buf_.addr + lm_s_off;
    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      auto& ly = layers_[i];
      const auto& lo = l_offs[i];
      ly.ln1 = fp16_misc_buf_.addr + lo.ln1;
      ly.ln2 = fp16_misc_buf_.addr + lo.ln2;
      ly.qn = fp16_misc_buf_.addr + lo.qn;
      ly.kn = fp16_misc_buf_.addr + lo.kn;
      ly.qkv_bias = lo.has_qkv_bias ? (fp16_misc_buf_.addr + lo.qkv_bias) : 0;
      ly.qkv = RepackedSlice{repacked_q4_buf_.addr + lo.qkv_q_off, repacked_s_buf_.addr + lo.qkv_s_off};
      ly.o = RepackedSlice{repacked_q4_buf_.addr + lo.o_q_off, repacked_s_buf_.addr + lo.o_s_off};
      ly.gu = RepackedSlice{repacked_q4_buf_.addr + lo.gu_q_off, repacked_s_buf_.addr + lo.gu_s_off};
      ly.d = RepackedSlice{repacked_q4_buf_.addr + lo.d_q_off, repacked_s_buf_.addr + lo.d_s_off};
      if (lo.has_router) {
        ly.router_w = fp16_misc_buf_.addr + lo.router_w;
        ly.router_bias = lo.has_router_bias ? (fp16_misc_buf_.addr + lo.router_bias) : 0;
      }
    }

    // Load & GPU-repack MoE experts per-layer into DEVICE_LOCAL buffers
    if (has_moe_) {
      moe_fp16_scales_ = (moe_hdr_.flags & 1u) != 0;
      moe_fused_gu_ = (moe_hdr_.flags & 2u) != 0;
      const std::uint32_t bits = (moe_hdr_.bits == 4) ? 4u : 2u;
      const std::size_t raw_bpb = (bits == 4u) ? 32 : 16;
      const std::size_t raw_sc_bytes = moe_fp16_scales_ ? 2 : 4;
      const std::size_t nb_h = moe_hdr_.hiddenSize / 64;
      const std::size_t nb_i = moe_hdr_.moeInterSize / 64;
      const std::size_t moe_i = moe_hdr_.moeInterSize;
      const std::size_t moe_h = moe_hdr_.hiddenSize;

      std::size_t raw_gate_q_bytes = 0, raw_gate_bytes = 0, raw_up_q_bytes = 0, raw_up_bytes = 0;
      if (moe_fused_gu_) {
        raw_gate_q_bytes = 2 * moe_i * nb_h * raw_bpb;
        raw_gate_bytes = raw_gate_q_bytes + 2 * moe_i * nb_h * raw_sc_bytes;
      } else {
        raw_gate_q_bytes = moe_i * nb_h * raw_bpb;
        raw_gate_bytes = raw_gate_q_bytes + moe_i * nb_h * raw_sc_bytes;
        raw_up_q_bytes = raw_gate_q_bytes;
        raw_up_bytes = raw_gate_bytes;
      }
      const std::size_t raw_down_q_bytes = moe_h * nb_i * raw_bpb;
      const std::size_t raw_down_bytes = raw_down_q_bytes + moe_h * nb_i * raw_sc_bytes;
      const std::size_t raw_expert_stride = alignUp64(raw_gate_bytes + raw_up_bytes + raw_down_bytes);
      const std::size_t raw_layer_bytes = static_cast<std::size_t>(moe_hdr_.numExperts) * raw_expert_stride;

      const std::size_t tile_rows = (bits == 4u) ? 16 : 32;
      const std::size_t n_tiles_i = (moe_i + tile_rows - 1) / tile_rows;
      const std::size_t n_tiles_h = (moe_h + tile_rows - 1) / tile_rows;
      const std::size_t sc_per_tile = tile_rows * 2;
      moe_gate_q_bytes_ = n_tiles_i * nb_h * 32 * 16;
      moe_gate_bytes_ = alignUp64(moe_gate_q_bytes_ + n_tiles_i * nb_h * sc_per_tile);
      moe_up_q_bytes_ = moe_gate_q_bytes_;
      moe_up_bytes_ = moe_gate_bytes_;
      moe_down_q_bytes_ = n_tiles_h * nb_i * 32 * 16;
      moe_down_bytes_ = alignUp64(moe_down_q_bytes_ + n_tiles_h * nb_i * sc_per_tile);
      moe_expert_stride_ = alignUp64(moe_gate_bytes_ + moe_up_bytes_ + moe_down_bytes_);
      moe_layer_bytes_ = static_cast<std::size_t>(moe_hdr_.numExperts) * moe_expert_stride_;

      initMoePipelines(bits, moe_fp16_scales_ ? 1u : 0u);

      VkBuf raw_moe_stg = vk_.createBuffer(raw_layer_bytes, true, false);
      std::vector<std::uint8_t> read_tmp;
      moe_layer_bufs_.resize(moe_hdr_.numLayers);
      const VkPipe& repack_pipe = (bits == 4u) ? p_repack_moe_q4_ : p_repack_moe_q2_;
      const std::uint32_t gx_i = static_cast<std::uint32_t>(n_tiles_i);
      const std::uint32_t gx_h = static_cast<std::uint32_t>(n_tiles_h);

      for (std::uint32_t l = 0; l < moe_hdr_.numLayers; ++l) {
        if (moe_hdr_.layerOffsets[l] == 0) continue;
        std::uint8_t* dst_ptr = nullptr;
        if (raw_moe_stg.mapped) {
          dst_ptr = static_cast<std::uint8_t*>(raw_moe_stg.mapped);
        } else {
          read_tmp.resize(raw_layer_bytes);
          dst_ptr = read_tmp.data();
        }
        std::size_t got = 0;
        while (got < raw_layer_bytes) {
          ssize_t r = ::pread(moe_fd, dst_ptr + got, raw_layer_bytes - got,
                              static_cast<off_t>(moe_hdr_.layerOffsets[l] + got));
          if (r <= 0) {
            ::close(moe_fd);
            throw std::runtime_error("Failed reading experts.mtran.bin layer");
          }
          got += static_cast<std::size_t>(r);
        }
        if (!raw_moe_stg.mapped) {
          vk_.uploadBuffer(raw_moe_stg, read_tmp.data(), raw_layer_bytes);
        }
        posix_fadvise(moe_fd, static_cast<off_t>(moe_hdr_.layerOffsets[l]),
                      static_cast<off_t>(raw_layer_bytes), POSIX_FADV_DONTNEED);

        VkBuf lb = vk_.createBuffer(moe_layer_bytes_, false, true);
        vk_.beginCmd();
        for (std::uint32_t e = 0; e < moe_hdr_.numExperts; ++e) {
          const VkDeviceAddress raw_e = raw_moe_stg.addr + static_cast<std::size_t>(e) * raw_expert_stride;
          const VkDeviceAddress dst_e = lb.addr + static_cast<std::size_t>(e) * moe_expert_stride_;

          VkDeviceAddress rg_q = raw_e, rg_s = raw_e + raw_gate_q_bytes;
          VkDeviceAddress ru_q = 0, ru_s = 0;
          if (moe_fused_gu_) {
            ru_q = raw_e + moe_i * nb_h * raw_bpb;
            rg_s = raw_e + raw_gate_q_bytes;
            ru_s = rg_s + moe_i * nb_h * raw_sc_bytes;
          } else {
            ru_q = raw_e + raw_gate_bytes;
            ru_s = ru_q + raw_up_q_bytes;
          }
          const VkDeviceAddress rd_q = raw_e + raw_gate_bytes + raw_up_bytes;
          const VkDeviceAddress rd_s = rd_q + raw_down_q_bytes;

          PcRepackQ pg{rg_q, rg_s, dst_e, dst_e + moe_gate_q_bytes_,
                       static_cast<std::uint32_t>(moe_i), static_cast<std::uint32_t>(moe_h), 1.0f};
          vk_.dispatch(repack_pipe, &pg, sizeof(pg), gx_i, static_cast<std::uint32_t>(nb_h));

          PcRepackQ pu{ru_q, ru_s, dst_e + moe_gate_bytes_, dst_e + moe_gate_bytes_ + moe_up_q_bytes_,
                       static_cast<std::uint32_t>(moe_i), static_cast<std::uint32_t>(moe_h), 1.0f};
          vk_.dispatch(repack_pipe, &pu, sizeof(pu), gx_i, static_cast<std::uint32_t>(nb_h));

          PcRepackQ pd{rd_q, rd_s, dst_e + moe_gate_bytes_ + moe_up_bytes_,
                       dst_e + moe_gate_bytes_ + moe_up_bytes_ + moe_down_q_bytes_,
                       static_cast<std::uint32_t>(moe_h), static_cast<std::uint32_t>(moe_i), residual_inv_scale_};
          vk_.dispatch(repack_pipe, &pd, sizeof(pd), gx_h, static_cast<std::uint32_t>(nb_i));
        }
        vk_.submitAndWait();
        moe_layer_bufs_[l] = lb;
        if (static_cast<int>(l) < cfg_.numHiddenLayers && layers_[l].is_moe) {
          layers_[l].moe_layer_addr = lb.addr;
        }
      }
      vk_.destroyBuffer(raw_moe_stg);
      ::close(moe_fd);
    }

    max_seq_ = std::min(std::max(cfg_.maxPositionEmbeddings, 2048), 8192);
    ctrl_buf_ = vk_.createBuffer(64, false, true);
    dec_state_ = vk_.createBuffer((1305u + 16u * 256u) * sizeof(std::int32_t), true, false);
    ensureScratch(16, 16);
  }

  ~VulkanLlmEngine() {
    for (auto& pe : prefix_lru_) vk_.destroyBuffer(pe.kv_buf);
    prefix_lru_.clear();
    for (auto& kv : shortlist_cache_) {
      vk_.destroyBuffer(kv.second.sl_ids_buf);
      vk_.destroyBuffer(kv.second.rep_q4_buf);
      vk_.destroyBuffer(kv.second.rep_s_buf);
    }
    shortlist_cache_.clear();
    vk_.destroyBuffer(kv_slab_);
    vk_.destroyBuffer(pref_k_ptrs_);
    vk_.destroyBuffer(pref_v_ptrs_);
    vk_.destroyBuffer(slot_pref_len_);
    vk_.destroyBuffer(pen_bits_);
    vk_.destroyBuffer(emb_q4_buf_);
    vk_.destroyBuffer(fp16_misc_buf_);
    vk_.destroyBuffer(repacked_q4_buf_);
    vk_.destroyBuffer(repacked_s_buf_);
    for (auto& lb : moe_layer_bufs_) vk_.destroyBuffer(lb);
    moe_layer_bufs_.clear();

    vk_.destroyBuffer(ctrl_buf_);
    vk_.destroyBuffer(dec_state_);
    vk_.destroyBuffer(in_ids_); vk_.destroyBuffer(pos_ids_); vk_.destroyBuffer(slot_ids_); vk_.destroyBuffer(kv_wpos_);
    vk_.destroyBuffer(next_tokens_); vk_.destroyBuffer(next_logits_); vk_.destroyBuffer(next_max_probs_);
    vk_.destroyBuffer(draft_check_toks_); vk_.destroyBuffer(draft_logits_);
    vk_.destroyBuffer(lm_indices_); vk_.destroyBuffer(lm_slots_);
    vk_.destroyBuffer(extra_pen_ids_); vk_.destroyBuffer(extra_pen_offs_); vk_.destroyBuffer(extra_pen_cnts_);
    vk_.destroyBuffer(hidden_); vk_.destroyBuffer(normed_); vk_.destroyBuffer(lm_hidden_);
    vk_.destroyBuffer(qkv_); vk_.destroyBuffer(q_); vk_.destroyBuffer(attn_);
    vk_.destroyBuffer(split_m_); vk_.destroyBuffer(split_l_); vk_.destroyBuffer(split_o_);
    vk_.destroyBuffer(branch_); vk_.destroyBuffer(gu_); vk_.destroyBuffer(act_);
    vk_.destroyBuffer(moe_top_exp_); vk_.destroyBuffer(moe_top_w_);
    vk_.destroyBuffer(moe_tile_exp_); vk_.destroyBuffer(moe_tile_m0_); vk_.destroyBuffer(moe_tile_cnt_);
    vk_.destroyBuffer(moe_num_tiles_); vk_.destroyBuffer(moe_sorted_tok_); vk_.destroyBuffer(moe_sorted_w_);
    vk_.destroyBuffer(moe_tok_cnt_); vk_.destroyBuffer(moe_tok_pos_);
    vk_.destroyBuffer(moe_act_h_); vk_.destroyBuffer(moe_tmp_);
    vk_.destroyBuffer(q8_xq_); vk_.destroyBuffer(q8_xs_); vk_.destroyBuffer(q8_xm_);
    vk_.destroyBuffer(argmax_vals_); vk_.destroyBuffer(argmax_idx_); vk_.destroyBuffer(argmax_exps_);

    vk_.destroyPipeline(p_repack_q4_f32_);
    vk_.destroyPipeline(p_repack_moe_q4_);
    vk_.destroyPipeline(p_repack_moe_q2_);
    vk_.destroyPipeline(p_gather_repack_sl_);
    vk_.destroyPipeline(p_gather_emb_);
    vk_.destroyPipeline(p_rmsnorm_);
    vk_.destroyPipeline(p_skip_rmsnorm_);
    vk_.destroyPipeline(p_quant_q8_repack_);
    vk_.destroyPipeline(p_q4_gemv_wg64_);
    vk_.destroyPipeline(p_q4_gemv_wg128_);
    vk_.destroyPipeline(p_q4_gemv_wg256_);
    vk_.destroyPipeline(p_q4_gemv_sk2_);
    vk_.destroyPipeline(p_q4_gemv_sk4_);
    vk_.destroyPipeline(p_q4_gemm4_);
    vk_.destroyPipeline(p_q4_gemm8_);
    vk_.destroyPipeline(p_q4_gemm_dp4a4_);
    vk_.destroyPipeline(p_q4_gemm_dp4a8_);
    vk_.destroyPipeline(p_rope_qknorm_kv_);
    vk_.destroyPipeline(p_gqa_attn_);
    vk_.destroyPipeline(p_gqa_reduce_);
    vk_.destroyPipeline(p_swiglu_);
    vk_.destroyPipeline(p_moe_router_);
    vk_.destroyPipeline(p_moe_schedule_);
    vk_.destroyPipeline(p_moe_gu_);
    vk_.destroyPipeline(p_moe_down_);
    vk_.destroyPipeline(p_moe_reduce_skip_);
    vk_.destroyPipeline(p_mark_pen_);
    vk_.destroyPipeline(p_gather_rows_);
    vk_.destroyPipeline(p_lm_gemv_);
    vk_.destroyPipeline(p_lm_gemm4_);
    vk_.destroyPipeline(p_lm_gemm8_);
    vk_.destroyPipeline(p_lm_gemm_dp4a8_);
    vk_.destroyPipeline(p_argmax2_);
    vk_.destroyPipeline(p_step_prep_);
    vk_.destroyPipeline(p_step_finish_);
  }

  const std::string& deviceName() const noexcept { return vk_.deviceName(); }

  void translate(const FrameRequest& req, std::vector<std::int32_t>& out_tokens,
                 bool& prefix_hit, std::uint32_t& forward_calls,
                 std::uint32_t& accepted_drafts, float& prefill_ms, float& decode_ms) {
    BatchFrameRequest breq;
    breq.sharedPrefixIds = req.prefixIds;
    breq.shortlistIds = req.shortlistIds;
    breq.stopIds = req.stopIds;
    breq.eosTokenId = req.eosTokenId;
    breq.repetitionPenalty = req.repetitionPenalty;
    breq.ngramSpeculative = req.ngramSpeculative;
    breq.specDraftLen = req.specDraftLen;
    breq.specJudgeMargin = req.specJudgeMargin;
    breq.moeTopKThreshold = req.moeTopKThreshold;
    breq.moeMinTopK = req.moeMinTopK;
    breq.oneShotDraftPrefill = req.oneShotDraftPrefill;
    breq.specJudgeStrictMargin = req.specJudgeStrictMargin;
    breq.specJudgeUncertainMargin = req.specJudgeUncertainMargin;
    breq.specFullPassAccept = req.specFullPassAccept;
    breq.items.push_back(BatchFrameItem{{}, req.suffixIds, {}, req.draftIds, req.maxNewTokens});
    std::vector<std::vector<std::int32_t>> batch_out;
    translateBatch(breq, batch_out, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
    out_tokens = std::move(batch_out[0]);
  }

  void translateBatch(const BatchFrameRequest& req, std::vector<std::vector<std::int32_t>>& batch_out,
                      bool& prefix_hit, std::uint32_t& forward_calls,
                      std::uint32_t& accepted_drafts, float& prefill_ms, float& decode_ms) {
    if (req.items.empty()) throw std::runtime_error("Empty batch items");
    const std::size_t B = req.items.size();
    batch_out.assign(B, {});
    prefix_hit = false;
    forward_calls = 0;
    accepted_drafts = 0;
    prefill_ms = 0.0f;
    decode_ms = 0.0f;

    float strict_margin = req.specJudgeStrictMargin;
    float uncertain_margin = req.specJudgeUncertainMargin;
    bool full_pass_accept = req.specFullPassAccept;
    resolveSpecAdaptiveEnv(strict_margin, uncertain_margin, full_pass_accept);
    const bool judge_active = (req.specJudgeMargin > 0.0f || strict_margin > 0.0f || uncertain_margin > 0.0f);
    const bool need_max_prob = (strict_margin > 0.0f || uncertain_margin > 0.0f);

    auto judgePass = [&](std::int32_t pred_tok, std::int32_t draft_tok,
                         float max_logit, float draft_logit, float max_prob) -> bool {
      if (pred_tok == draft_tok) return true;
      float eff_margin = req.specJudgeMargin;
      if (max_prob >= 0.85f && strict_margin > 0.0f) {
        eff_margin = strict_margin;
      } else if (max_prob < 0.65f && uncertain_margin > 0.0f) {
        eff_margin = uncertain_margin;
      }
      return eff_margin > 0.0f && (draft_logit >= max_logit - eff_margin);
    };

    std::vector<std::vector<std::int32_t>> eff_prefixes(B);
    std::vector<std::vector<std::int32_t>> eff_suffixes(B);
    for (std::size_t i = 0; i < B; ++i) {
      eff_prefixes[i] = !req.items[i].prefixIds.empty() ? req.items[i].prefixIds : req.sharedPrefixIds;
      eff_suffixes[i] = req.items[i].suffixIds;
      if (eff_suffixes[i].empty() && eff_prefixes[i].empty()) {
        throw std::runtime_error("Empty input tokens");
      }
      if (eff_suffixes[i].empty()) {
        eff_suffixes[i].push_back(eff_prefixes[i].back());
        eff_prefixes[i].pop_back();
      }
    }

    const std::size_t adaptive_k = (B >= 8) ? 0 : (B >= 4 ? std::min<std::size_t>(req.specDraftLen, 4) : std::min<std::size_t>(req.specDraftLen, 64));
    const std::size_t spec_k_max = std::min<std::size_t>(adaptive_k, 16);
    int max_local_needed = 0;
    int max_prefix_len = 0;
    std::size_t sum_suf_and_draft = 0;
    std::vector<int> oneshot_draft_lens(B, 0);
    for (std::size_t i = 0; i < B; ++i) {
      int d_len = 0;
      if (req.oneShotDraftPrefill && !req.items[i].draftIds.empty() && req.items[i].maxNewTokens > 1) {
        d_len = static_cast<int>(std::min<std::size_t>({
            req.items[i].draftIds.size(),
            static_cast<std::size_t>(req.items[i].maxNewTokens - 1),
            64}));
      }
      oneshot_draft_lens[i] = d_len;
      sum_suf_and_draft += eff_suffixes[i].size() + static_cast<std::size_t>(d_len);
      max_prefix_len = std::max(max_prefix_len, static_cast<int>(eff_prefixes[i].size()));
      const int total_need = static_cast<int>(eff_prefixes[i].size() + eff_suffixes[i].size() + req.items[i].maxNewTokens + spec_k_max + 4);
      if (total_need > max_seq_) {
        throw std::runtime_error("Prompt + generation exceeds allocated GPU max_seq");
      }
      const int local_need = static_cast<int>(eff_suffixes[i].size() + req.items[i].maxNewTokens + spec_k_max + 4);
      max_local_needed = std::max(max_local_needed, std::max(local_need, static_cast<int>(eff_prefixes[i].size())));
    }

    ensureKvSlots(B, max_local_needed);
    ensurePenBitsSlots(B);

    const bool do_rep = (req.repetitionPenalty != 1.0f);
    if (do_rep) {
      vk_.fillZero(pen_bits_, B * pen_words_per_slot_ * sizeof(std::uint32_t));
    }

    std::vector<ShortlistRef> item_sl(B, ShortlistRef{0, lm_rep_q4_, lm_rep_s_, cfg_.vocabSize});
    for (std::size_t i = 0; i < B; ++i) {
      const auto& sl_vec = !req.items[i].shortlistIds.empty() ? req.items[i].shortlistIds : req.shortlistIds;
      if (!sl_vec.empty()) {
        item_sl[i] = getOrUploadShortlist(sl_vec);
      }
    }

    const std::size_t max_m = std::max<std::size_t>({static_cast<std::size_t>(max_prefix_len), sum_suf_and_draft, B * (1 + spec_k_max)});
    const std::size_t max_lm = std::max<std::size_t>({sum_suf_and_draft, B * (1 + spec_k_max), 16});
    ensureScratch(max_m, max_lm);

    std::unordered_set<std::int32_t> stop_set(req.stopIds.begin(), req.stopIds.end());
    auto is_stop = [&](std::int32_t tok) { return tok == req.eosTokenId || stop_set.count(tok) != 0; };

    const float moe_thresh = req.moeTopKThreshold;
    const int moe_min_k = req.moeMinTopK > 0 ? req.moeMinTopK : 2;
    const std::size_t prefix_cap = std::max<std::size_t>(128, B + 16);

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> past_lens(B, 0);
    std::vector<VkDeviceAddress> h_pref_k(B, 0), h_pref_v(B, 0);
    std::vector<int> h_pref_len(B, 0);

    // 1) Shared / Per-item Read-Only Prefix KV Lookup / Prefill
    for (std::size_t i = 0; i < B; ++i) {
      if (eff_prefixes[i].empty()) continue;
      const int plen = static_cast<int>(eff_prefixes[i].size());
      const std::uint64_t h = hashPrefix32(eff_prefixes[i]);
      VulkanPrefixEntry* hit = lookupPrefix(eff_prefixes[i], h);
      if (hit) {
        if (i == 0) prefix_hit = true;
      } else {
        std::vector<std::int32_t> ppos(plen);
        std::vector<int> pslot(plen, 0), pwpos(plen);
        for (int k = 0; k < plen; ++k) { ppos[k] = k; pwpos[k] = k; }
        std::vector<VkDeviceAddress> zero_pk(B, 0), zero_pv(B, 0);
        std::vector<int> zero_pl(B, 0);
        uploadPrefixBindings(zero_pk, zero_pv, zero_pl);

        forwardTokens(eff_prefixes[i].data(), ppos.data(), pslot.data(), pwpos.data(), plen,
                      nullptr, nullptr, &item_sl[i],
                      nullptr, nullptr, nullptr, nullptr, 0,
                      req.repetitionPenalty, moe_thresh, moe_min_k, false,
                      nullptr, nullptr, nullptr, nullptr);
        forward_calls++;

        VulkanPrefixEntry entry;
        entry.hash = h;
        entry.prefixIds = eff_prefixes[i];
        entry.plen = plen;
        const std::size_t total_elems = static_cast<std::size_t>(cfg_.numHiddenLayers) * cfg_.numKeyValueHeads * plen * cfg_.headDim;
        const std::size_t half_bytes = total_elems * 2;
        entry.kv_buf = vk_.createBuffer(half_bytes * 2, false, true);
        entry.k_addr = entry.kv_buf.addr;
        entry.v_addr = entry.kv_buf.addr + half_bytes;

        const std::size_t layer_stride = static_cast<std::size_t>(cfg_.numKeyValueHeads) * kv_seq_cap_ * cfg_.headDim;
        const std::size_t slab_v_off = kv_slot_cap_ * static_cast<std::size_t>(cfg_.numHiddenLayers) * layer_stride * 2;
        std::vector<VkBufferCopy> copies;
        copies.reserve(static_cast<std::size_t>(cfg_.numHiddenLayers) * cfg_.numKeyValueHeads * 2);
        const std::size_t chunk_bytes = static_cast<std::size_t>(plen) * cfg_.headDim * 2;
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            const std::size_t src_off = (static_cast<std::size_t>(l) * layer_stride +
                                         static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim) * 2;
            const std::size_t dst_off = (static_cast<std::size_t>(l) * cfg_.numKeyValueHeads + kvh) * plen * cfg_.headDim * 2;
            copies.push_back(VkBufferCopy{src_off, dst_off, chunk_bytes});
            copies.push_back(VkBufferCopy{slab_v_off + src_off, half_bytes + dst_off, chunk_bytes});
          }
        }
        vk_.beginCmd();
        vk_.copyBuffer(kv_slab_.buf, entry.kv_buf.buf, static_cast<std::uint32_t>(copies.size()), copies.data());
        vk_.submitAndWait();

        while (prefix_lru_.size() >= prefix_cap) {
          vk_.destroyBuffer(prefix_lru_.back().kv_buf);
          prefix_lru_.pop_back();
        }
        prefix_lru_.push_front(std::move(entry));
        hit = &prefix_lru_.front();
      }
      h_pref_k[i] = hit->k_addr;
      h_pref_v[i] = hit->v_addr;
      h_pref_len[i] = plen;
      past_lens[i] = plen;
    }
    uploadPrefixBindings(h_pref_k, h_pref_v, h_pref_len);

    if (do_rep) {
      std::vector<std::int32_t> pref_toks;
      std::vector<int> pref_slots;
      for (std::size_t i = 0; i < B; ++i) {
        for (std::int32_t tok : eff_prefixes[i]) {
          pref_toks.push_back(tok);
          pref_slots.push_back(static_cast<int>(i));
        }
      }
      if (!pref_toks.empty()) {
        markPenBitsHost(pref_toks.data(), pref_slots.data(), pref_toks.size());
      }
    }

    // 2) Packed Batched Suffix + 1-Shot Draft Prefill
    std::vector<std::int32_t> pack_toks, pack_pos, extra_pen_ids, pre_draft_checks;
    std::vector<int> pack_slots, pack_wpos, pack_lm_idx, pack_lm_slots, extra_pen_offs, extra_pen_cnts;
    std::vector<ShortlistRef> pre_lm_sl;
    std::vector<int> item_lm_start(B), item_lm_count(B);

    for (std::size_t i = 0; i < B; ++i) {
      const auto& suf = eff_suffixes[i];
      const int slen = static_cast<int>(suf.size());
      const int d_len = oneshot_draft_lens[i];
      const int ex_off = static_cast<int>(extra_pen_ids.size());
      const int tok_off = static_cast<int>(pack_toks.size());

      for (int j = 0; j < slen; ++j) {
        pack_toks.push_back(suf[j]);
        pack_pos.push_back(past_lens[i] + j);
        pack_slots.push_back(static_cast<int>(i));
        pack_wpos.push_back(past_lens[i] + j);
        extra_pen_ids.push_back(suf[j]);
      }
      for (int j = 0; j < d_len; ++j) {
        const std::int32_t dt = static_cast<std::int32_t>(req.items[i].draftIds[j]);
        pack_toks.push_back(dt);
        pack_pos.push_back(past_lens[i] + slen + j);
        pack_slots.push_back(static_cast<int>(i));
        pack_wpos.push_back(past_lens[i] + slen + j);
        extra_pen_ids.push_back(dt);
      }

      item_lm_start[i] = static_cast<int>(pack_lm_idx.size());
      item_lm_count[i] = 1 + d_len;
      for (int j = 0; j <= d_len; ++j) {
        pack_lm_idx.push_back(tok_off + slen - 1 + j);
        pack_lm_slots.push_back(static_cast<int>(i));
        pre_lm_sl.push_back(item_sl[i]);
        extra_pen_offs.push_back(ex_off);
        extra_pen_cnts.push_back(slen + j);
        pre_draft_checks.push_back((j < d_len && judge_active)
                                       ? static_cast<std::int32_t>(req.items[i].draftIds[j])
                                       : -1);
      }
    }

    const int M_pre_lm = static_cast<int>(pack_lm_idx.size());
    std::vector<std::int32_t> pre_preds(M_pre_lm, 0);
    std::vector<float> pre_pred_logits(M_pre_lm, 0.0f);
    std::vector<float> pre_draft_logits(M_pre_lm, -INFINITY);
    std::vector<float> pre_max_probs(M_pre_lm, 1.0f);

    forwardTokens(pack_toks.data(), pack_pos.data(), pack_slots.data(), pack_wpos.data(),
                  static_cast<int>(pack_toks.size()),
                  pack_lm_idx.data(), pack_lm_slots.data(), pre_lm_sl.data(),
                  extra_pen_ids.data(), extra_pen_offs.data(), extra_pen_cnts.data(),
                  judge_active ? pre_draft_checks.data() : nullptr,
                  M_pre_lm, req.repetitionPenalty, moe_thresh, moe_min_k, need_max_prob,
                  pre_preds.data(),
                  judge_active ? pre_pred_logits.data() : nullptr,
                  judge_active ? pre_draft_logits.data() : nullptr,
                  need_max_prob ? pre_max_probs.data() : nullptr);
    forward_calls++;

    std::vector<GpuDraftMatcher> matchers(B);
    for (std::size_t i = 0; i < B; ++i) matchers[i].reset(req.items[i].draftIds);

    std::vector<std::int32_t> cur_toks(B, 0);
    std::vector<bool> item_finished(B, false);
    std::vector<std::int32_t> pre_acc_toks;
    std::vector<int> pre_acc_slots;
    for (std::size_t i = 0; i < B; ++i) {
      const int lm0 = item_lm_start[i];
      const int d_len = oneshot_draft_lens[i];
      const int slen = static_cast<int>(eff_suffixes[i].size());
      if (do_rep) {
        for (std::int32_t tok : eff_suffixes[i]) {
          pre_acc_toks.push_back(tok);
          pre_acc_slots.push_back(static_cast<int>(i));
        }
      }
      int accepted = 0;
      std::int32_t bonus_tok = pre_preds[lm0];
      for (int j = 0; j < d_len; ++j) {
        const std::int32_t d_tok = static_cast<std::int32_t>(req.items[i].draftIds[j]);
        const bool ok = judgePass(pre_preds[lm0 + j], d_tok,
                                  pre_pred_logits[lm0 + j], pre_draft_logits[lm0 + j],
                                  pre_max_probs[lm0 + j]);
        if (ok) {
          accepted++;
          bonus_tok = pre_preds[lm0 + j + 1];
        } else {
          bonus_tok = pre_preds[lm0 + j];
          break;
        }
      }
      past_lens[i] += slen + accepted;
      bool hit_stop = false;
      for (int j = 0; j < accepted; ++j) {
        const std::int32_t dt = static_cast<std::int32_t>(req.items[i].draftIds[j]);
        if (do_rep) {
          pre_acc_toks.push_back(dt);
          pre_acc_slots.push_back(static_cast<int>(i));
        }
        if (is_stop(dt) || batch_out[i].size() >= req.items[i].maxNewTokens) {
          hit_stop = true;
          break;
        }
        batch_out[i].push_back(dt);
      }
      accepted_drafts += static_cast<std::uint32_t>(accepted);
      if (accepted > 0) matchers[i].advance(static_cast<std::size_t>(accepted));
      if (full_pass_accept && d_len > 0 && accepted == d_len &&
          static_cast<std::size_t>(d_len) == req.items[i].draftIds.size()) {
        item_finished[i] = true;
        cur_toks[i] = req.eosTokenId;
      } else {
        cur_toks[i] = hit_stop ? req.eosTokenId : bonus_tok;
      }
    }

    if (do_rep && !pre_acc_toks.empty()) {
      markPenBitsHost(pre_acc_toks.data(), pre_acc_slots.data(), pre_acc_toks.size());
    }

    const auto t_prefill = std::chrono::steady_clock::now();
    prefill_ms = std::chrono::duration<float, std::milli>(t_prefill - t0).count();

    // 3) Active-Slot Batched Speculative Decode + Multi-Step Single-CommandBuffer No-Draft Decode
    std::vector<std::size_t> active_slots;
    for (std::size_t i = 0; i < B; ++i) {
      if (!item_finished[i] && !is_stop(cur_toks[i]) && batch_out[i].size() < req.items[i].maxNewTokens) {
        active_slots.push_back(i);
      }
    }

    std::vector<std::vector<std::int32_t>> slot_drafts(B);
    std::vector<bool> slot_from_bergamot(B, false);
    std::vector<std::int32_t> step_toks, step_pos, step_next, step_draft_checks;
    std::vector<float> step_next_logits, step_draft_logits, step_max_probs;
    std::vector<int> step_slots, step_wpos, step_lm_idx, step_lm_slots, step_ex_offs, step_ex_cnts;
    std::vector<ShortlistRef> step_lm_sl;
    std::vector<int> slot_off(B), slot_len(B);

    while (!active_slots.empty()) {
      const std::size_t cur_active = active_slots.size();
      const std::size_t cur_k_cap = (cur_active >= 8) ? 0
                                  : (cur_active >= 4 ? std::min<std::size_t>(req.specDraftLen, 4)
                                                     : std::min<std::size_t>(req.specDraftLen, 16));

      bool any_spec_possible = false;
      if (cur_k_cap > 0) {
        if (req.ngramSpeculative && cur_active <= 4) {
          any_spec_possible = true;
        } else {
          for (std::size_t s : active_slots) {
            if (!matchers[s].empty()) { any_spec_possible = true; break; }
          }
        }
      }

      bool same_active_sl = true;
      const ShortlistRef& first_sl = item_sl[active_slots[0]];
      for (std::size_t i = 1; i < cur_active; ++i) {
        const ShortlistRef& cur_sl = item_sl[active_slots[i]];
        if (cur_sl.ids_addr != first_sl.ids_addr || cur_sl.cnt != first_sl.cnt) {
          same_active_sl = false;
          break;
        }
      }

      if (!any_spec_possible && same_active_sl) {
        std::vector<std::size_t> run_slots;
        run_slots.reserve(cur_active);
        int max_rem = 0;
        for (std::size_t s : active_slots) {
          if (batch_out[s].size() + 1 >= req.items[s].maxNewTokens) {
            batch_out[s].push_back(cur_toks[s]);
            continue;
          }
          run_slots.push_back(s);
          const int rem = static_cast<int>(req.items[s].maxNewTokens - batch_out[s].size() - 1);
          max_rem = std::max(max_rem, rem);
        }
        if (run_slots.empty()) break;

        const int chunk_cap = has_moe_
            ? (run_slots.size() <= 4 ? 4 : 2)
            : (run_slots.size() == 1 ? 8 : (run_slots.size() <= 16 ? 4 : 2));
        const int steps = std::min<int>({chunk_cap, max_rem, 16});

        if (steps >= 1) {
          const int produced = forwardMultiStepBatch(
              run_slots, cur_toks, past_lens, batch_out, req.items,
              steps, req.eosTokenId, req.stopIds, first_sl,
              req.repetitionPenalty, moe_thresh, moe_min_k);
          forward_calls += static_cast<std::uint32_t>(produced);

          const auto* st = static_cast<const std::int32_t*>(dec_state_.mapped);
          const int curB = static_cast<int>(run_slots.size());
          active_slots.clear();
          for (int i = 0; i < curB; ++i) {
            const std::size_t s = run_slots[i];
            bool stopped_i = false;
            for (int k = 0; k < produced; ++k) {
              if (stopped_i) break;
              batch_out[s].push_back(cur_toks[s]);
              past_lens[s] += 1;
              const std::int32_t nxt = st[1305 + k * curB + i];
              cur_toks[s] = nxt;
              if (is_stop(nxt) || batch_out[s].size() >= req.items[s].maxNewTokens) {
                stopped_i = true;
              }
            }
            if (!stopped_i) active_slots.push_back(s);
          }
          continue;
        }
      }

      step_toks.clear(); step_pos.clear(); step_slots.clear(); step_wpos.clear();
      step_lm_idx.clear(); step_lm_slots.clear(); step_ex_offs.clear(); step_ex_cnts.clear();
      step_lm_sl.clear(); step_draft_checks.clear();

      std::vector<std::size_t> run_slots;
      run_slots.reserve(cur_active);
      for (std::size_t s : active_slots) {
        const std::int32_t prev_tok = batch_out[s].empty() ? 0 : batch_out[s].back();
        const bool has_prev = !batch_out[s].empty();
        batch_out[s].push_back(cur_toks[s]);
        if (batch_out[s].size() >= req.items[s].maxNewTokens) continue;
        run_slots.push_back(s);

        const std::size_t rem = req.items[s].maxNewTokens - batch_out[s].size();
        const std::size_t k_budget = std::min(cur_k_cap, rem);
        slot_drafts[s].clear();
        slot_from_bergamot[s] = false;
        const bool allow_skip1 = (req.specJudgeMargin >= 2.0f && !has_moe_ && cur_active <= 2 && rem >= 4);
        if (k_budget > 0 && !matchers[s].empty()) {
          slot_from_bergamot[s] = matchers[s].propose(prev_tok, has_prev, cur_toks[s], k_budget, allow_skip1, is_stop, slot_drafts[s]);
        } else if (!matchers[s].empty()) {
          matchers[s].observeNoDraft(prev_tok, has_prev, cur_toks[s]);
        }
        if (slot_drafts[s].empty() && k_budget > 0 && req.ngramSpeculative && cur_active <= 4) {
          findNgramDraft32(eff_suffixes[s], batch_out[s], k_budget, req.eosTokenId, stop_set, slot_drafts[s]);
        }
      }
      if (run_slots.empty()) break;

      for (std::size_t s : run_slots) {
        const int K = static_cast<int>(slot_drafts[s].size());
        const int off = static_cast<int>(step_toks.size());
        slot_off[s] = off;
        slot_len[s] = 1 + K;
        step_toks.push_back(cur_toks[s]);
        step_pos.push_back(past_lens[s]);
        step_slots.push_back(static_cast<int>(s));
        step_wpos.push_back(past_lens[s]);
        for (int i = 0; i < K; ++i) {
          step_toks.push_back(slot_drafts[s][i]);
          step_pos.push_back(past_lens[s] + 1 + i);
          step_slots.push_back(static_cast<int>(s));
          step_wpos.push_back(past_lens[s] + 1 + i);
        }
      }
      const int M_step = static_cast<int>(step_toks.size());
      for (std::size_t s : run_slots) {
        const int off = slot_off[s];
        const int len = slot_len[s];
        const int K = len - 1;
        for (int i = 0; i < len; ++i) {
          step_lm_idx.push_back(off + i);
          step_lm_slots.push_back(static_cast<int>(s));
          step_lm_sl.push_back(item_sl[s]);
          step_ex_offs.push_back(off);
          step_ex_cnts.push_back(i + 1);
          step_draft_checks.push_back((i < K && judge_active) ? slot_drafts[s][i] : -1);
        }
      }

      step_next.resize(M_step);
      step_next_logits.resize(M_step);
      step_draft_logits.assign(M_step, -INFINITY);
      step_max_probs.assign(M_step, 1.0f);
      forwardTokens(step_toks.data(), step_pos.data(), step_slots.data(), step_wpos.data(), M_step,
                    step_lm_idx.data(), step_lm_slots.data(), step_lm_sl.data(),
                    step_toks.data(), step_ex_offs.data(), step_ex_cnts.data(),
                    judge_active ? step_draft_checks.data() : nullptr,
                    M_step, req.repetitionPenalty, moe_thresh, moe_min_k, need_max_prob,
                    step_next.data(),
                    judge_active ? step_next_logits.data() : nullptr,
                    judge_active ? step_draft_logits.data() : nullptr,
                    need_max_prob ? step_max_probs.data() : nullptr);
      forward_calls++;

      std::vector<std::int32_t> acc_toks;
      std::vector<int> acc_slots;
      active_slots.clear();
      for (std::size_t s : run_slots) {
        const int off = slot_off[s];
        const int K = static_cast<int>(slot_drafts[s].size());
        int accepted = 0;
        std::int32_t bonus_tok = step_next[off];
        for (int i = 0; i < K; ++i) {
          const bool ok = judgePass(step_next[off + i], slot_drafts[s][i],
                                    step_next_logits[off + i], step_draft_logits[off + i],
                                    step_max_probs[off + i]);
          if (ok) {
            accepted++;
            bonus_tok = step_next[off + i + 1];
          } else {
            bonus_tok = step_next[off + i];
            break;
          }
        }
        past_lens[s] += 1 + accepted;
        if (do_rep) {
          for (int i = 0; i < 1 + accepted; ++i) {
            acc_toks.push_back(step_toks[off + i]);
            acc_slots.push_back(static_cast<int>(s));
          }
        }
        for (int i = 0; i < accepted; ++i) batch_out[s].push_back(slot_drafts[s][i]);
        accepted_drafts += static_cast<std::uint32_t>(accepted);
        if (slot_from_bergamot[s]) matchers[s].advance(static_cast<std::size_t>(accepted));
        cur_toks[s] = bonus_tok;
        if (!is_stop(bonus_tok) && batch_out[s].size() < req.items[s].maxNewTokens) {
          active_slots.push_back(s);
        }
      }
      if (do_rep && !acc_toks.empty()) {
        markPenBitsHost(acc_toks.data(), acc_slots.data(), acc_toks.size());
      }
    }

    const auto t_end = std::chrono::steady_clock::now();
    decode_ms = std::chrono::duration<float, std::milli>(t_end - t_prefill).count();
  }

 private:
  struct ShortlistRef {
    VkDeviceAddress ids_addr = 0;
    VkDeviceAddress q4_addr = 0;
    VkDeviceAddress s_addr = 0;
    int cnt = 0;
  };

  struct ShortlistDevEntry {
    VkBuf sl_ids_buf;
    VkBuf rep_q4_buf;
    VkBuf rep_s_buf;
    std::size_t len = 0;
  };

  void initPipelines() {
    is_intel_ = (vk_.vendorId() == 0x8086u);
    const std::uint32_t gemv_sg = is_intel_ ? 32u : 64u;
    const std::uint32_t gemm_sg = is_intel_ ? 16u : 64u;
    const std::uint32_t norm_sg = is_intel_ ? 32u : 64u;
    const std::uint32_t use_u16_bits = is_intel_ ? 1u : 0u;

    VkSpecializationMapEntry u16_me{0, 0, sizeof(std::uint32_t)};
    VkSpecializationInfo u16_si{1, &u16_me, sizeof(use_u16_bits), &use_u16_bits};

    std::uint32_t f32_sc = 0u;
    VkSpecializationMapEntry rp_me{0, 0, sizeof(std::uint32_t)};
    VkSpecializationInfo rp_f32_si{1, &rp_me, sizeof(f32_sc), &f32_sc};

    auto mk = [&](const std::uint32_t* code, std::size_t bytes, std::uint32_t pc_sz,
                  std::uint32_t sg = 32u, const VkSpecializationInfo* spec = nullptr) -> VkPipe {
      VkShaderModule sm = vk_.createShaderModule(code, bytes);
      VkPipe p = vk_.createPipeline(sm, pc_sz, spec, sg);
      vk_.destroyShaderModule(sm);
      return p;
    };

    p_repack_q4_f32_ = mk(kSpv_repack_q4, sizeof(kSpv_repack_q4), sizeof(PcRepackQ), 32u, &rp_f32_si);
    p_gather_repack_sl_ = mk(kSpv_gather_repack_sl, sizeof(kSpv_gather_repack_sl), sizeof(PcGatherRepackSl), 32u);
    p_gather_emb_ = mk(kSpv_gather_emb_q4, sizeof(kSpv_gather_emb_q4), sizeof(PcGatherEmbQ4), norm_sg);
    p_rmsnorm_ = mk(kSpv_rmsnorm, sizeof(kSpv_rmsnorm), sizeof(PcRmsNorm), norm_sg);
    p_skip_rmsnorm_ = mk(kSpv_skip_rmsnorm, sizeof(kSpv_skip_rmsnorm), sizeof(PcSkipRmsNorm), norm_sg);
    p_quant_q8_repack_ = mk(kSpv_quantize_q8_repacked, sizeof(kSpv_quantize_q8_repacked), sizeof(PcQuantQ8Repack), norm_sg);
    p_q4_gemv_wg64_ = mk(kSpv_q4_gemv_fp16_wg64, sizeof(kSpv_q4_gemv_fp16_wg64), sizeof(PcQ4Gemv), gemv_sg, &u16_si);
    p_q4_gemv_wg128_ = mk(kSpv_q4_gemv_fp16_wg128, sizeof(kSpv_q4_gemv_fp16_wg128), sizeof(PcQ4Gemv), gemv_sg, &u16_si);
    p_q4_gemv_wg256_ = mk(kSpv_q4_gemv_fp16_wg256, sizeof(kSpv_q4_gemv_fp16_wg256), sizeof(PcQ4Gemv), gemv_sg, &u16_si);
    p_q4_gemv_sk2_ = mk(kSpv_q4_gemv_fp16_sk2, sizeof(kSpv_q4_gemv_fp16_sk2), sizeof(PcQ4Gemv), gemv_sg, &u16_si);
    p_q4_gemv_sk4_ = mk(kSpv_q4_gemv_fp16_sk4, sizeof(kSpv_q4_gemv_fp16_sk4), sizeof(PcQ4Gemv), gemv_sg, &u16_si);
    p_q4_gemm4_ = mk(kSpv_q4_gemm_fp16_tm4, sizeof(kSpv_q4_gemm_fp16_tm4), sizeof(PcQ4Gemm), gemm_sg, &u16_si);
    p_q4_gemm8_ = mk(kSpv_q4_gemm_fp16_tm8, sizeof(kSpv_q4_gemm_fp16_tm8), sizeof(PcQ4Gemm), gemm_sg, &u16_si);
    if (vk_.hasDp4a()) {
      p_q4_gemm_dp4a4_ = mk(kSpv_q4_gemm_dp4a_tm4, sizeof(kSpv_q4_gemm_dp4a_tm4), sizeof(PcQ4GemmDp4a), gemm_sg);
      p_q4_gemm_dp4a8_ = mk(kSpv_q4_gemm_dp4a_tm8, sizeof(kSpv_q4_gemm_dp4a_tm8), sizeof(PcQ4GemmDp4a), gemm_sg);
      p_lm_gemm_dp4a8_ = mk(kSpv_lmhead_gemm_dp4a_tm8, sizeof(kSpv_lmhead_gemm_dp4a_tm8), sizeof(PcLmGemmDp4a), gemm_sg);
    }
    p_rope_qknorm_kv_ = mk(kSpv_rope_qknorm_kv, sizeof(kSpv_rope_qknorm_kv), sizeof(PcRopeQkNormKv), norm_sg);
    p_gqa_attn_ = mk(kSpv_gqa_attn_split, sizeof(kSpv_gqa_attn_split), sizeof(PcGqaAttn), 32u);
    p_gqa_reduce_ = mk(kSpv_gqa_split_reduce, sizeof(kSpv_gqa_split_reduce), sizeof(PcGqaReduce), norm_sg);
    p_swiglu_ = mk(kSpv_swiglu, sizeof(kSpv_swiglu), sizeof(PcSwiglu), norm_sg);
    p_mark_pen_ = mk(kSpv_mark_pen_bits, sizeof(kSpv_mark_pen_bits), sizeof(PcMarkPen), norm_sg);
    p_gather_rows_ = mk(kSpv_gather_rows, sizeof(kSpv_gather_rows), sizeof(PcGatherRows), norm_sg);
    p_lm_gemv_ = mk(kSpv_lmhead_gemv_argmax, sizeof(kSpv_lmhead_gemv_argmax), sizeof(PcLmGemv), gemv_sg, &u16_si);
    p_lm_gemm4_ = mk(kSpv_lmhead_gemm_argmax_tm4, sizeof(kSpv_lmhead_gemm_argmax_tm4), sizeof(PcLmGemm), gemm_sg, &u16_si);
    p_lm_gemm8_ = mk(kSpv_lmhead_gemm_argmax_tm8, sizeof(kSpv_lmhead_gemm_argmax_tm8), sizeof(PcLmGemm), gemm_sg, &u16_si);
    p_argmax2_ = mk(kSpv_argmax_stage2, sizeof(kSpv_argmax_stage2), sizeof(PcArgmax2), norm_sg);
    p_step_prep_ = mk(kSpv_step_ctrl_prep, sizeof(kSpv_step_ctrl_prep), sizeof(PcStepPrep), norm_sg);
    p_step_finish_ = mk(kSpv_step_ctrl_finish, sizeof(kSpv_step_ctrl_finish), sizeof(PcStepFinish), norm_sg);
  }

  void initMoePipelines(std::uint32_t bits, std::uint32_t fp16_scales) {
    moe_bits_ = bits;
    const std::uint32_t norm_sg = is_intel_ ? 32u : 64u;
    const std::uint32_t gemm_sg = is_intel_ ? 16u : 64u;
    const std::uint32_t use_u16_bits = is_intel_ ? 1u : 0u;

    auto mk = [&](const std::uint32_t* code, std::size_t bytes, std::uint32_t pc_sz,
                  std::uint32_t sg, const VkSpecializationInfo* spec = nullptr) -> VkPipe {
      VkShaderModule sm = vk_.createShaderModule(code, bytes);
      VkPipe p = vk_.createPipeline(sm, pc_sz, spec, sg);
      vk_.destroyShaderModule(sm);
      return p;
    };

    {
      VkSpecializationMapEntry me{0, 0, sizeof(std::uint32_t)};
      VkSpecializationInfo si{1, &me, sizeof(fp16_scales), &fp16_scales};
      p_repack_moe_q4_ = mk(kSpv_repack_q4, sizeof(kSpv_repack_q4), sizeof(PcRepackQ), 32u, &si);
      p_repack_moe_q2_ = mk(kSpv_repack_q2, sizeof(kSpv_repack_q2), sizeof(PcRepackQ), 32u, &si);
    }

    p_moe_router_ = mk(kSpv_moe_router_topk, sizeof(kSpv_moe_router_topk), sizeof(PcMoeRouter), norm_sg);
    p_moe_schedule_ = mk(kSpv_moe_count_schedule, sizeof(kSpv_moe_count_schedule), sizeof(PcMoeSchedule), norm_sg);
    p_moe_reduce_skip_ = mk(kSpv_moe_reduce_skip_rmsnorm, sizeof(kSpv_moe_reduce_skip_rmsnorm), sizeof(PcMoeReduceSkip), norm_sg);

    std::uint32_t vals[2] = {bits, use_u16_bits};
    VkSpecializationMapEntry mes[2] = {
        {0, 0, sizeof(std::uint32_t)},
        {1, sizeof(std::uint32_t), sizeof(std::uint32_t)},
    };
    VkSpecializationInfo si{2, mes, sizeof(vals), vals};
    p_moe_gu_ = mk(kSpv_moe_grouped_gu_swiglu, sizeof(kSpv_moe_grouped_gu_swiglu), sizeof(PcMoeGu), gemm_sg, &si);
    p_moe_down_ = mk(kSpv_moe_grouped_down, sizeof(kSpv_moe_grouped_down), sizeof(PcMoeDown), gemm_sg, &si);
  }

  VulkanPrefixEntry* lookupPrefix(const std::vector<std::int32_t>& ids, std::uint64_t h) {
    for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
      if (it->hash == h && it->prefixIds == ids) {
        prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, it);
        return &prefix_lru_.front();
      }
    }
    return nullptr;
  }

  ShortlistRef getOrUploadShortlist(const std::vector<std::int32_t>& sl) {
    const std::uint64_t h = hashPrefix32(sl) ^ (static_cast<std::uint64_t>(sl.size()) * 0x9e3779b97f4a7c15ULL);
    auto it = shortlist_cache_.find(h);
    if (it != shortlist_cache_.end() && it->second.len == sl.size()) {
      return ShortlistRef{it->second.sl_ids_buf.addr, it->second.rep_q4_buf.addr,
                          it->second.rep_s_buf.addr, static_cast<int>(it->second.len)};
    }
    if (shortlist_cache_.size() >= 64) {
      for (auto& kv : shortlist_cache_) {
        vk_.destroyBuffer(kv.second.sl_ids_buf);
        vk_.destroyBuffer(kv.second.rep_q4_buf);
        vk_.destroyBuffer(kv.second.rep_s_buf);
      }
      shortlist_cache_.clear();
    }
    ShortlistDevEntry entry;
    entry.len = sl.size();
    entry.sl_ids_buf = vk_.createBuffer(sl.size() * sizeof(std::int32_t), false, true);
    vk_.uploadBuffer(entry.sl_ids_buf, sl.data(), sl.size() * sizeof(std::int32_t));

    const std::size_t n_tiles = (sl.size() + 15) / 16;
    const std::size_t nb = static_cast<std::size_t>(cfg_.hiddenSize / 64);
    entry.rep_q4_buf = vk_.createBuffer(n_tiles * nb * 32 * 16, false, true);
    entry.rep_s_buf = vk_.createBuffer(n_tiles * nb * 16 * 2, false, true);

    vk_.beginCmd();
    PcGatherRepackSl gpc{
        lm_rep_q4_, lm_rep_s_, entry.sl_ids_buf.addr,
        entry.rep_q4_buf.addr, entry.rep_s_buf.addr,
        static_cast<std::uint32_t>(sl.size()), static_cast<std::uint32_t>(cfg_.hiddenSize)};
    vk_.dispatch(p_gather_repack_sl_, &gpc, sizeof(gpc),
                 static_cast<std::uint32_t>(n_tiles), static_cast<std::uint32_t>(nb));
    vk_.submitAndWait();

    ShortlistRef ref{entry.sl_ids_buf.addr, entry.rep_q4_buf.addr, entry.rep_s_buf.addr, static_cast<int>(entry.len)};
    shortlist_cache_.emplace(h, std::move(entry));
    return ref;
  }

  void uploadPrefixBindings(
      const std::vector<VkDeviceAddress>& pk,
      const std::vector<VkDeviceAddress>& pv,
      const std::vector<int>& plen) {
    const std::size_t n = pk.size();
    vk_.uploadBuffer(pref_k_ptrs_, pk.data(), n * sizeof(VkDeviceAddress));
    vk_.uploadBuffer(pref_v_ptrs_, pv.data(), n * sizeof(VkDeviceAddress));
    vk_.uploadBuffer(slot_pref_len_, plen.data(), n * sizeof(int));
  }

  void markPenBitsHost(const std::int32_t* ids, const int* slots, std::size_t n) {
    if (pen_bits_.mapped) {
      auto* words = static_cast<std::uint32_t*>(pen_bits_.mapped);
      for (std::size_t i = 0; i < n; ++i) {
        const std::int32_t tok = ids[i];
        const int slot = slots ? slots[i] : 0;
        if (tok >= 0 && tok < cfg_.vocabSize) {
          words[static_cast<std::size_t>(slot) * pen_words_per_slot_ + (static_cast<std::uint32_t>(tok) >> 5)] |=
              (1u << (static_cast<std::uint32_t>(tok) & 31u));
        }
      }
      return;
    }
    for (std::size_t off = 0; off < n; off += scratch_m_) {
      const std::uint32_t cnt = static_cast<std::uint32_t>(std::min(scratch_m_, n - off));
      vk_.uploadBuffer(in_ids_, ids + off, cnt * sizeof(std::int32_t));
      vk_.uploadBuffer(slot_ids_, slots + off, cnt * sizeof(int));
      vk_.beginCmd();
      PcMarkPen pc{in_ids_.addr, slot_ids_.addr, pen_bits_.addr, cnt,
                   static_cast<std::uint32_t>(cfg_.vocabSize), static_cast<std::uint32_t>(pen_words_per_slot_)};
      vk_.dispatch(p_mark_pen_, &pc, sizeof(pc), (cnt + 255u) / 256u);
      vk_.submitAndWait();
    }
  }

  void ensureKvSlots(std::size_t num_slots, int needed_local_seq) {
    const int target_seq = std::min(max_seq_, std::max(256, ((needed_local_seq + 255) / 256) * 256));
    if (num_slots <= kv_slot_cap_ && target_seq <= kv_seq_cap_) return;

    const std::size_t new_slots = std::max(num_slots, kv_slot_cap_);
    const int new_seq = std::max(target_seq, kv_seq_cap_);
    const std::size_t half_elems = new_slots * static_cast<std::size_t>(cfg_.numHiddenLayers) *
                                   cfg_.numKeyValueHeads * new_seq * cfg_.headDim;

    vk_.destroyBuffer(kv_slab_);
    kv_slab_ = vk_.createBuffer(2 * half_elems * 2, false, true);
    d_k_slab_ = kv_slab_.addr;
    d_v_slab_ = kv_slab_.addr + half_elems * 2;

    if (new_slots > kv_slot_cap_) {
      vk_.destroyBuffer(pref_k_ptrs_);
      vk_.destroyBuffer(pref_v_ptrs_);
      vk_.destroyBuffer(slot_pref_len_);
      pref_k_ptrs_ = vk_.createBuffer(new_slots * sizeof(VkDeviceAddress), true, false);
      pref_v_ptrs_ = vk_.createBuffer(new_slots * sizeof(VkDeviceAddress), true, false);
      slot_pref_len_ = vk_.createBuffer(new_slots * sizeof(int), true, false);
    }
    kv_slot_cap_ = new_slots;
    kv_seq_cap_ = new_seq;
  }

  void ensurePenBitsSlots(std::size_t num_slots) {
    pen_words_per_slot_ = (cfg_.vocabSize + 31) / 32;
    if (num_slots <= pen_bits_slots_) return;
    vk_.destroyBuffer(pen_bits_);
    const std::size_t total_words = num_slots * static_cast<std::size_t>(pen_words_per_slot_);
    pen_bits_ = vk_.createBuffer(total_words * sizeof(std::uint32_t), true, false);
    vk_.fillZero(pen_bits_, total_words * sizeof(std::uint32_t));
    pen_bits_slots_ = num_slots;
  }

  void ensureScratch(std::size_t M, std::size_t M_lm) {
    auto reallocBuf = [&](VkBuf& b, std::size_t bytes, bool map_host) {
      vk_.destroyBuffer(b);
      b = vk_.createBuffer(bytes, map_host, !map_host);
    };
    if (M > scratch_m_) {
      const std::size_t new_m = std::max<std::size_t>(M, 16);
      const int H = cfg_.hiddenSize;
      const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
      const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
      const int max_splits = 8;

      reallocBuf(in_ids_, new_m * sizeof(std::int32_t), true);
      reallocBuf(pos_ids_, new_m * sizeof(std::int32_t), true);
      reallocBuf(slot_ids_, new_m * sizeof(int), true);
      reallocBuf(kv_wpos_, new_m * sizeof(int), true);
      reallocBuf(hidden_, new_m * H * sizeof(std::uint16_t), false);
      reallocBuf(normed_, new_m * H * sizeof(std::uint16_t), false);
      reallocBuf(qkv_, new_m * (q_dim + 2 * kv_dim) * sizeof(std::uint16_t), false);
      reallocBuf(q_, new_m * q_dim * sizeof(std::uint16_t), false);
      reallocBuf(attn_, new_m * q_dim * sizeof(std::uint16_t), false);
      reallocBuf(split_m_, new_m * cfg_.numAttentionHeads * max_splits * sizeof(float), false);
      reallocBuf(split_l_, new_m * cfg_.numAttentionHeads * max_splits * sizeof(float), false);
      reallocBuf(split_o_, new_m * cfg_.numAttentionHeads * max_splits * cfg_.headDim * sizeof(float), false);
      reallocBuf(branch_, new_m * H * sizeof(std::uint16_t), false);
      reallocBuf(gu_, new_m * 2 * max_inter_ * sizeof(std::uint16_t), false);
      reallocBuf(act_, new_m * max_inter_ * sizeof(std::uint16_t), false);
      const std::size_t max_k = static_cast<std::size_t>(std::max(H, max_inter_));
      const std::size_t max_nb = (max_k + 63u) / 64u;
      reallocBuf(q8_xq_, new_m * max_nb * 16u * sizeof(std::int32_t), false);
      reallocBuf(q8_xs_, new_m * max_nb * sizeof(std::uint16_t), false);
      reallocBuf(q8_xm_, new_m * max_nb * sizeof(std::int32_t), false);
      if (has_moe_) {
        const int top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
        const int moe_i = static_cast<int>(moe_hdr_.moeInterSize);
        const std::size_t max_a = new_m * static_cast<std::size_t>(top_k);
        reallocBuf(moe_top_exp_, max_a * sizeof(int), false);
        reallocBuf(moe_top_w_, max_a * sizeof(float), false);
        reallocBuf(moe_tile_exp_, max_a * sizeof(int), false);
        reallocBuf(moe_tile_m0_, max_a * sizeof(int), false);
        reallocBuf(moe_tile_cnt_, max_a * sizeof(int), false);
        reallocBuf(moe_num_tiles_, sizeof(int), false);
        reallocBuf(moe_sorted_tok_, max_a * sizeof(int), false);
        reallocBuf(moe_sorted_w_, max_a * sizeof(float), false);
        reallocBuf(moe_tok_cnt_, new_m * sizeof(int), false);
        reallocBuf(moe_tok_pos_, max_a * sizeof(int), false);
        reallocBuf(moe_act_h_, max_a * moe_i * sizeof(std::uint16_t), false);
        reallocBuf(moe_tmp_, max_a * H * sizeof(std::uint16_t), false);
      }
      scratch_m_ = new_m;
    }
    if (M_lm > scratch_lm_) {
      const std::size_t new_lm = std::max<std::size_t>(M_lm, 16);
      const std::size_t max_n_chunks = static_cast<std::size_t>((cfg_.vocabSize + 127) / 128);
      reallocBuf(next_tokens_, new_lm * sizeof(std::int32_t), true);
      reallocBuf(next_logits_, new_lm * sizeof(float), true);
      reallocBuf(next_max_probs_, new_lm * sizeof(float), true);
      reallocBuf(draft_check_toks_, new_lm * sizeof(std::int32_t), true);
      reallocBuf(draft_logits_, new_lm * sizeof(float), true);
      reallocBuf(lm_indices_, new_lm * sizeof(int), true);
      reallocBuf(lm_slots_, new_lm * sizeof(int), true);
      reallocBuf(lm_hidden_, new_lm * cfg_.hiddenSize * sizeof(std::uint16_t), false);
      reallocBuf(extra_pen_offs_, new_lm * sizeof(int), true);
      reallocBuf(extra_pen_cnts_, new_lm * sizeof(int), true);
      reallocBuf(argmax_vals_, new_lm * max_n_chunks * sizeof(float), false);
      reallocBuf(argmax_idx_, new_lm * max_n_chunks * sizeof(int), false);
      reallocBuf(argmax_exps_, new_lm * max_n_chunks * sizeof(float), false);
      scratch_lm_ = new_lm;
    }
    if (extra_pen_cap_ < M * 64) {
      extra_pen_cap_ = std::max<std::size_t>(M * 64, 4096);
      reallocBuf(extra_pen_ids_, extra_pen_cap_ * sizeof(std::int32_t), true);
    }
  }

  void cmdQ4Matmul(VkDeviceAddress x_addr, const RepackedSlice& w,
                   VkDeviceAddress bias_addr, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                   VkDeviceAddress out_addr, VkDeviceAddress ctrl_addr) {
    if (M == 1u) {
      PcQ4Gemv mpc{x_addr, w.q_addr, w.s_addr, bias_addr, out_addr, ctrl_addr, N, K};
      const std::uint32_t total_tiles = (N + 15u) / 16u;
      if (K > 2048u) {
        if (is_intel_) {
          vk_.dispatch(p_q4_gemv_sk2_, &mpc, sizeof(mpc), (total_tiles + 3u) / 4u);
        } else {
          vk_.dispatch(p_q4_gemv_sk4_, &mpc, sizeof(mpc), (total_tiles + 1u) / 2u);
        }
      } else if (total_tiles <= 160u) {
        if (is_intel_) {
          vk_.dispatch(p_q4_gemv_wg128_, &mpc, sizeof(mpc), (total_tiles + 3u) / 4u);
        } else {
          vk_.dispatch(p_q4_gemv_wg64_, &mpc, sizeof(mpc), (total_tiles + 1u) / 2u);
        }
      } else {
        vk_.dispatch(p_q4_gemv_wg256_, &mpc, sizeof(mpc), (total_tiles + 7u) / 8u);
      }
    } else if (M >= 4u && vk_.hasDp4a()) {
      PcQuantQ8Repack qpc{x_addr, q8_xq_.addr, q8_xs_.addr, q8_xm_.addr, ctrl_addr, M, K};
      vk_.dispatch(p_quant_q8_repack_, &qpc, sizeof(qpc), K / 64u, M);
      vk_.barrierCompute();
      PcQ4GemmDp4a mpc{q8_xq_.addr, q8_xs_.addr, q8_xm_.addr, w.q_addr, w.s_addr, bias_addr, out_addr, ctrl_addr, M, N, K};
      if (M <= 4u) {
        vk_.dispatch(p_q4_gemm_dp4a4_, &mpc, sizeof(mpc), (N + 127u) / 128u, 1u);
      } else {
        vk_.dispatch(p_q4_gemm_dp4a8_, &mpc, sizeof(mpc), (N + 127u) / 128u, (M + 7u) / 8u);
      }
    } else if (M <= 4u) {
      PcQ4Gemm mpc{x_addr, w.q_addr, w.s_addr, bias_addr, out_addr, ctrl_addr, M, N, K};
      vk_.dispatch(p_q4_gemm4_, &mpc, sizeof(mpc), (N + 63u) / 64u, (M + 3u) / 4u);
    } else {
      PcQ4Gemm mpc{x_addr, w.q_addr, w.s_addr, bias_addr, out_addr, ctrl_addr, M, N, K};
      vk_.dispatch(p_q4_gemm8_, &mpc, sizeof(mpc), (N + 63u) / 64u, (M + 7u) / 8u);
    }
  }

  void encodeTransformerPass(std::uint32_t M, std::uint32_t num_splits, float moe_thresh,
                             std::uint32_t moe_min_k, VkDeviceAddress ctrl_addr = 0) {
    const std::uint32_t H = static_cast<std::uint32_t>(cfg_.hiddenSize);
    const std::uint32_t q_dim = static_cast<std::uint32_t>(cfg_.numAttentionHeads * cfg_.headDim);
    const std::uint32_t kv_dim = static_cast<std::uint32_t>(cfg_.numKeyValueHeads * cfg_.headDim);
    const std::uint32_t qkv_dim = q_dim + 2u * kv_dim;
    const std::uint32_t total_heads = static_cast<std::uint32_t>(cfg_.numAttentionHeads + 2 * cfg_.numKeyValueHeads);
    const float eps_eff = cfg_.rmsNormEps * residual_inv_scale_ * residual_inv_scale_;

    PcGatherEmbQ4 epc{d_emb_q4_, d_emb_s_, in_ids_.addr, hidden_.addr, ctrl_addr,
                      H, static_cast<std::uint32_t>(cfg_.vocabSize), M, 1.0f};
    vk_.dispatch(p_gather_emb_, &epc, sizeof(epc), (H + 255u) / 256u, M);
    vk_.barrierCompute();

    PcRmsNorm npc{hidden_.addr, layers_[0].ln1, normed_.addr, ctrl_addr, H, eps_eff};
    vk_.dispatch(p_rmsnorm_, &npc, sizeof(npc), M);
    vk_.barrierCompute();

    for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
      const auto& ly = layers_[l];
      const std::uint32_t inter = static_cast<std::uint32_t>(ly.inter);

      cmdQ4Matmul(normed_.addr, ly.qkv, ly.qkv_bias, M, qkv_dim, H, qkv_.addr, ctrl_addr);
      vk_.barrierCompute();

      PcRopeQkNormKv rpc{
          qkv_.addr, pos_ids_.addr, d_cos_, d_sin_, ly.qn, ly.kn,
          slot_ids_.addr, kv_wpos_.addr, slot_pref_len_.addr,
          q_.addr, d_k_slab_, d_v_slab_, ctrl_addr,
          static_cast<std::uint32_t>(l), static_cast<std::uint32_t>(cfg_.numHiddenLayers),
          static_cast<std::uint32_t>(cfg_.numAttentionHeads), static_cast<std::uint32_t>(cfg_.numKeyValueHeads),
          static_cast<std::uint32_t>(cfg_.headDim), static_cast<std::uint32_t>(kv_seq_cap_),
          cfg_.rmsNormEps, cfg_.qkNormBeforeRope ? 1u : 0u, M};
      vk_.dispatch(p_rope_qknorm_kv_, &rpc, sizeof(rpc), total_heads, M);
      vk_.barrierCompute();

      PcGqaAttn apc{
          q_.addr, d_k_slab_, d_v_slab_, pref_k_ptrs_.addr, pref_v_ptrs_.addr, slot_pref_len_.addr,
          slot_ids_.addr, kv_wpos_.addr, attn_.addr, split_m_.addr, split_l_.addr, split_o_.addr, ctrl_addr,
          static_cast<std::uint32_t>(l), static_cast<std::uint32_t>(cfg_.numHiddenLayers),
          M, static_cast<std::uint32_t>(cfg_.numAttentionHeads), static_cast<std::uint32_t>(cfg_.numKeyValueHeads),
          static_cast<std::uint32_t>(kv_seq_cap_), static_cast<std::uint32_t>(cfg_.headDim), num_splits};
      vk_.dispatch(p_gqa_attn_, &apc, sizeof(apc), static_cast<std::uint32_t>(cfg_.numKeyValueHeads), M, num_splits);
      vk_.barrierCompute();

      if (num_splits > 1u) {
        PcGqaReduce rdpc{split_m_.addr, split_l_.addr, split_o_.addr, attn_.addr, ctrl_addr,
                         M, static_cast<std::uint32_t>(cfg_.numAttentionHeads),
                         static_cast<std::uint32_t>(cfg_.headDim), num_splits};
        vk_.dispatch(p_gqa_reduce_, &rdpc, sizeof(rdpc), static_cast<std::uint32_t>(cfg_.numAttentionHeads), M);
        vk_.barrierCompute();
      }

      cmdQ4Matmul(attn_.addr, ly.o, 0, M, H, q_dim, branch_.addr, ctrl_addr);
      vk_.barrierCompute();

      PcSkipRmsNorm spc1{hidden_.addr, branch_.addr, ly.ln2, normed_.addr, ctrl_addr, H, eps_eff};
      vk_.dispatch(p_skip_rmsnorm_, &spc1, sizeof(spc1), M);
      vk_.barrierCompute();

      cmdQ4Matmul(normed_.addr, ly.gu, 0, M, 2u * inter, H, gu_.addr, ctrl_addr);
      vk_.barrierCompute();

      PcSwiglu swpc{gu_.addr, act_.addr, ctrl_addr, inter, M};
      vk_.dispatch(p_swiglu_, &swpc, sizeof(swpc), (M * inter + 255u) / 256u);
      vk_.barrierCompute();

      cmdQ4Matmul(act_.addr, ly.d, 0, M, H, inter, branch_.addr, ctrl_addr);

      const VkDeviceAddress next_ln = (l + 1 < cfg_.numHiddenLayers) ? layers_[l + 1].ln1 : d_final_ln_;
      if (ly.is_moe) {
        const std::uint32_t E = moe_hdr_.numExperts;
        const std::uint32_t moe_i = moe_hdr_.moeInterSize;
        const std::uint32_t top_k = static_cast<std::uint32_t>(
            std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK)));
        const float route_scale = cfg_.routerScalingFactor > 0.0f ? cfg_.routerScalingFactor : moe_hdr_.routeScale;
        const std::uint32_t num_assign = M * top_k;
        const std::uint32_t max_tiles = std::min(num_assign, E + (num_assign + 15u) / 16u);
        const std::uint32_t moe_row_div = (moe_bits_ == 4u) ? 128u : 256u;

        PcMoeRouter rmpc{normed_.addr, ly.router_w, ly.router_bias, moe_top_exp_.addr, moe_top_w_.addr, ctrl_addr,
                         M, H, E, top_k, route_scale, moe_thresh, moe_min_k};
        vk_.dispatch(p_moe_router_, &rmpc, sizeof(rmpc), M);
        vk_.barrierCompute();

        PcMoeSchedule scpc{moe_top_exp_.addr, moe_top_w_.addr, moe_tile_exp_.addr, moe_tile_m0_.addr,
                           moe_tile_cnt_.addr, moe_num_tiles_.addr, moe_sorted_tok_.addr, moe_sorted_w_.addr,
                           moe_tok_cnt_.addr, moe_tok_pos_.addr, ctrl_addr, num_assign, E, top_k, M};
        vk_.dispatch(p_moe_schedule_, &scpc, sizeof(scpc), 1u);
        vk_.barrierCompute();

        PcMoeGu gupc{normed_.addr, ly.moe_layer_addr, moe_expert_stride_, moe_gate_q_bytes_,
                     moe_gate_bytes_, moe_up_q_bytes_, moe_tile_exp_.addr, moe_tile_m0_.addr,
                     moe_tile_cnt_.addr, moe_num_tiles_.addr, moe_sorted_tok_.addr, moe_act_h_.addr, ctrl_addr, H, moe_i};
        vk_.dispatch(p_moe_gu_, &gupc, sizeof(gupc), (moe_i + moe_row_div - 1u) / moe_row_div, max_tiles);
        vk_.barrierCompute();

        PcMoeDown dnpc{moe_act_h_.addr, ly.moe_layer_addr, moe_expert_stride_,
                       moe_gate_bytes_ + moe_up_bytes_, moe_down_q_bytes_,
                       moe_tile_exp_.addr, moe_tile_m0_.addr, moe_tile_cnt_.addr, moe_num_tiles_.addr,
                       moe_sorted_w_.addr, moe_tmp_.addr, ctrl_addr, H, moe_i};
        vk_.dispatch(p_moe_down_, &dnpc, sizeof(dnpc), (H + moe_row_div - 1u) / moe_row_div, max_tiles);
        vk_.barrierCompute();

        PcMoeReduceSkip rspc{hidden_.addr, branch_.addr, moe_tmp_.addr, moe_tok_cnt_.addr,
                             moe_tok_pos_.addr, next_ln, normed_.addr, ctrl_addr, H, top_k, eps_eff};
        vk_.dispatch(p_moe_reduce_skip_, &rspc, sizeof(rspc), M);
        vk_.barrierCompute();
      } else {
        vk_.barrierCompute();
        PcSkipRmsNorm spc2{hidden_.addr, branch_.addr, next_ln, normed_.addr, ctrl_addr, H, eps_eff};
        vk_.dispatch(p_skip_rmsnorm_, &spc2, sizeof(spc2), M);
        vk_.barrierCompute();
      }
      if (ctrl_addr == 0ul) {
        const int flush_stride = (has_moe_ && M >= 256u) ? 2 : 4;
        if (((has_moe_ && M >= 32u) || M >= 256u) &&
            ((l + 1) % flush_stride == 0) && (l + 1 < cfg_.numHiddenLayers)) {
          vk_.submitAndWait();
          vk_.beginCmd();
        }
      }
    }
  }

  void encodeLmHeadPass(
      std::uint32_t M_lm, const ShortlistRef& sl, float rep_penalty,
      bool has_lm_indices, bool has_extra_pen, bool has_judge, bool need_max_prob,
      std::uint32_t single_slot, std::uint32_t single_ex_cnt, std::int32_t single_draft_tok,
      VkDeviceAddress d_out_toks, VkDeviceAddress d_out_best_logits, VkDeviceAddress d_out_draft_logits,
      VkDeviceAddress d_out_max_probs, VkDeviceAddress ctrl_addr = 0) {
    const std::uint32_t H = static_cast<std::uint32_t>(cfg_.hiddenSize);
    const std::uint32_t count = static_cast<std::uint32_t>(sl.cnt);
    VkDeviceAddress lm_x = normed_.addr;
    if (has_lm_indices) {
      PcGatherRows grpc{normed_.addr, lm_indices_.addr, lm_hidden_.addr, ctrl_addr, M_lm, H};
      vk_.dispatch(p_gather_rows_, &grpc, sizeof(grpc), (M_lm * H + 255u) / 256u);
      vk_.barrierCompute();
      lm_x = lm_hidden_.addr;
    }

    const VkDeviceAddress exps_addr = need_max_prob ? argmax_exps_.addr : 0ul;
    std::uint32_t argmax_chunks = 1u;
    if (M_lm == 1u) {
      const std::uint32_t full_gx = (count + 127u) / 128u;
      argmax_chunks = is_intel_ ? std::min(64u, full_gx) : full_gx;
      PcLmGemv lpc{
          lm_x, sl.q4_addr, sl.s_addr, sl.ids_addr,
          pen_bits_.addr + static_cast<std::uint64_t>(single_slot) * pen_words_per_slot_ * sizeof(std::uint32_t),
          (single_ex_cnt > 0u) ? extra_pen_ids_.addr : 0ul,
          has_judge ? d_out_draft_logits : 0ul,
          argmax_vals_.addr, argmax_idx_.addr, exps_addr, ctrl_addr,
          single_ex_cnt, rep_penalty, count, H, single_draft_tok};
      vk_.dispatch(p_lm_gemv_, &lpc, sizeof(lpc), argmax_chunks);
    } else {
      argmax_chunks = (count + 127u) / 128u;
      if (M_lm >= 4u && vk_.hasDp4a()) {
        PcQuantQ8Repack qpc{lm_x, q8_xq_.addr, q8_xs_.addr, q8_xm_.addr, ctrl_addr, M_lm, H};
        vk_.dispatch(p_quant_q8_repack_, &qpc, sizeof(qpc), H / 64u, M_lm);
        vk_.barrierCompute();
        PcLmGemmDp4a lpc{
            q8_xq_.addr, q8_xs_.addr, q8_xm_.addr, sl.q4_addr, sl.s_addr, sl.ids_addr,
            pen_bits_.addr, lm_slots_.addr,
            has_extra_pen ? extra_pen_ids_.addr : 0ul,
            has_extra_pen ? extra_pen_offs_.addr : 0ul,
            has_extra_pen ? extra_pen_cnts_.addr : 0ul,
            has_judge ? draft_check_toks_.addr : 0ul,
            has_judge ? d_out_draft_logits : 0ul,
            argmax_vals_.addr, argmax_idx_.addr, exps_addr, ctrl_addr,
            rep_penalty, M_lm, count, H, static_cast<std::uint32_t>(pen_words_per_slot_)};
        vk_.dispatch(p_lm_gemm_dp4a8_, &lpc, sizeof(lpc), argmax_chunks, (M_lm + 7u) / 8u);
      } else {
        PcLmGemm lpc{
            lm_x, sl.q4_addr, sl.s_addr, sl.ids_addr,
            pen_bits_.addr, lm_slots_.addr,
            has_extra_pen ? extra_pen_ids_.addr : 0ul,
            has_extra_pen ? extra_pen_offs_.addr : 0ul,
            has_extra_pen ? extra_pen_cnts_.addr : 0ul,
            has_judge ? draft_check_toks_.addr : 0ul,
            has_judge ? d_out_draft_logits : 0ul,
            argmax_vals_.addr, argmax_idx_.addr, exps_addr, ctrl_addr,
            rep_penalty, M_lm, count, H, static_cast<std::uint32_t>(pen_words_per_slot_)};
        if (M_lm <= 4u) {
          vk_.dispatch(p_lm_gemm4_, &lpc, sizeof(lpc), argmax_chunks, (M_lm + 3u) / 4u);
        } else {
          vk_.dispatch(p_lm_gemm8_, &lpc, sizeof(lpc), argmax_chunks, (M_lm + 7u) / 8u);
        }
      }
    }
    vk_.barrierCompute();

    PcArgmax2 a2pc{
        argmax_vals_.addr, argmax_idx_.addr, exps_addr, sl.ids_addr,
        d_out_toks, has_judge ? d_out_best_logits : 0ul,
        need_max_prob ? d_out_max_probs : 0ul, ctrl_addr,
        argmax_chunks, M_lm};
    vk_.dispatch(p_argmax2_, &a2pc, sizeof(a2pc), M_lm);
  }

  int forwardMultiStepBatch(
      const std::vector<std::size_t>& run_slots,
      const std::vector<std::int32_t>& cur_toks,
      const std::vector<int>& past_lens,
      const std::vector<std::vector<std::int32_t>>& batch_out,
      const std::vector<BatchFrameItem>& items,
      int steps,
      std::int32_t eos_token_id,
      const std::vector<std::int32_t>& stop_ids,
      const ShortlistRef& sl,
      float rep_penalty,
      float moe_thresh,
      int moe_min_k) {
    const int curB = static_cast<int>(run_slots.size());
    auto* st = static_cast<std::int32_t*>(dec_state_.mapped);
    st[0] = curB;
    st[1] = 0;  // step_count
    st[2] = 1;  // any_active
    const int stop_cnt = static_cast<int>(std::min<std::size_t>(stop_ids.size(), 16));
    st[3] = stop_cnt;
    st[4] = steps;
    st[5] = (rep_penalty != 1.0f) ? 1 : 0;
    st[6] = eos_token_id;
    st[7] = cfg_.vocabSize;
    st[8] = pen_words_per_slot_;
    for (int i = 0; i < stop_cnt; ++i) st[9 + i] = stop_ids[i];

    int max_wpos = 0;
    for (int i = 0; i < curB; ++i) {
      const std::size_t s = run_slots[i];
      st[25 + i] = static_cast<std::int32_t>(s);
      st[281 + i] = past_lens[s];
      st[537 + i] = cur_toks[s];
      st[793 + i] = static_cast<std::int32_t>(items[s].maxNewTokens - batch_out[s].size() - 1);
      st[1049 + i] = 0;
      max_wpos = std::max(max_wpos, past_lens[s] + steps);
    }

    const std::uint32_t num_splits = (curB == 1 && max_wpos >= 16)
        ? (max_wpos >= 128 ? 8u : 4u)
        : ((curB <= 8 && max_wpos >= 128) ? 4u : 1u);

    vk_.beginCmd();
    for (int s = 0; s < steps; ++s) {
      PcStepPrep ppc{
          dec_state_.addr, in_ids_.addr, pos_ids_.addr, slot_ids_.addr,
          kv_wpos_.addr, lm_slots_.addr, ctrl_buf_.addr,
          static_cast<std::uint32_t>(kv_seq_cap_)};
      vk_.dispatch(p_step_prep_, &ppc, sizeof(ppc), 1u);
      vk_.barrierCompute();

      encodeTransformerPass(static_cast<std::uint32_t>(curB), num_splits, moe_thresh,
                            static_cast<std::uint32_t>(moe_min_k), ctrl_buf_.addr);

      encodeLmHeadPass(static_cast<std::uint32_t>(curB), sl, rep_penalty,
                       false, false, false, false,
                       static_cast<std::uint32_t>(run_slots[0]), 0u, -1,
                       next_tokens_.addr, 0ul, 0ul, 0ul, ctrl_buf_.addr);
      vk_.barrierCompute();

      PcStepFinish fpc{dec_state_.addr, next_tokens_.addr, pen_bits_.addr, ctrl_buf_.addr};
      vk_.dispatch(p_step_finish_, &fpc, sizeof(fpc), 1u);
      vk_.barrierCompute();
    }
    vk_.submitAndWait();
    return st[1];
  }

  void forwardTokens(
      const std::int32_t* token_ids,
      const std::int32_t* pos_ids,
      const int* slot_ids,
      const int* kv_write_pos,
      int M,
      const int* lm_indices,
      const int* lm_slots,
      const ShortlistRef* lm_sls,
      const std::int32_t* extra_pen_ids,
      const int* extra_pen_offs,
      const int* extra_pen_cnts,
      const std::int32_t* draft_check_toks,
      int M_lm,
      float rep_penalty,
      float moe_thresh,
      int moe_min_k,
      bool need_max_prob,
      std::int32_t* out_next_tokens,
      float* out_next_logits,
      float* out_draft_logits,
      float* out_max_probs) {
    int max_wpos = 0;
    for (int i = 0; i < M; ++i) max_wpos = std::max(max_wpos, kv_write_pos[i]);
    const std::uint32_t num_splits = (M == 1 && max_wpos >= 16)
        ? (max_wpos >= 128 ? 8u : 4u)
        : ((M <= 8 && max_wpos >= 128) ? 4u : 1u);

    vk_.uploadBuffer(in_ids_, token_ids, M * sizeof(std::int32_t));
    vk_.uploadBuffer(pos_ids_, pos_ids, M * sizeof(std::int32_t));
    vk_.uploadBuffer(slot_ids_, slot_ids, M * sizeof(int));
    vk_.uploadBuffer(kv_wpos_, kv_write_pos, M * sizeof(int));

    if (M_lm <= 0 || !out_next_tokens) {
      vk_.beginCmd();
      encodeTransformerPass(static_cast<std::uint32_t>(M), num_splits, moe_thresh, static_cast<std::uint32_t>(moe_min_k));
      vk_.submitAndWait();
      return;
    }

    const ShortlistRef& common_sl = lm_sls[0];
    bool same_sl = true;
    for (int i = 1; i < M_lm; ++i) {
      if (lm_sls[i].ids_addr != common_sl.ids_addr || lm_sls[i].cnt != common_sl.cnt) {
        same_sl = false;
        break;
      }
    }

    const bool has_judge = (draft_check_toks != nullptr);
    if (has_judge) {
      vk_.uploadBuffer(draft_check_toks_, draft_check_toks, M_lm * sizeof(std::int32_t));
      std::vector<float> neg_inf(M_lm, -INFINITY);
      vk_.uploadBuffer(draft_logits_, neg_inf.data(), M_lm * sizeof(float));
    }

    auto downloadResults = [&](int cnt) {
      if (next_tokens_.mapped) {
        std::memcpy(out_next_tokens, next_tokens_.mapped, cnt * sizeof(std::int32_t));
      }
      if (has_judge && out_next_logits && out_draft_logits) {
        if (next_logits_.mapped) std::memcpy(out_next_logits, next_logits_.mapped, cnt * sizeof(float));
        if (draft_logits_.mapped) std::memcpy(out_draft_logits, draft_logits_.mapped, cnt * sizeof(float));
      }
      if (need_max_prob && out_max_probs && next_max_probs_.mapped) {
        std::memcpy(out_max_probs, next_max_probs_.mapped, cnt * sizeof(float));
      }
    };

    if (same_sl && M_lm == 1) {
      const int slot = lm_slots ? lm_slots[0] : 0;
      const int ex_cnt = extra_pen_cnts ? extra_pen_cnts[0] : 0;
      const int ex_off = extra_pen_offs ? extra_pen_offs[0] : 0;
      if (ex_cnt > 0 && extra_pen_ids) {
        if (static_cast<std::size_t>(ex_cnt) > extra_pen_cap_) {
          vk_.destroyBuffer(extra_pen_ids_);
          extra_pen_cap_ = static_cast<std::size_t>(ex_cnt);
          extra_pen_ids_ = vk_.createBuffer(extra_pen_cap_ * sizeof(std::int32_t), true, false);
        }
        vk_.uploadBuffer(extra_pen_ids_, extra_pen_ids + ex_off, ex_cnt * sizeof(std::int32_t));
      }
      const bool need_gather = (M != 1 && lm_indices != nullptr);
      if (need_gather) vk_.uploadBuffer(lm_indices_, lm_indices, sizeof(int));

      vk_.beginCmd();
      encodeTransformerPass(static_cast<std::uint32_t>(M), num_splits, moe_thresh, static_cast<std::uint32_t>(moe_min_k));
      encodeLmHeadPass(1u, common_sl, rep_penalty, need_gather, ex_cnt > 0, has_judge, need_max_prob,
                       static_cast<std::uint32_t>(slot), static_cast<std::uint32_t>(ex_cnt),
                       has_judge ? draft_check_toks[0] : -1,
                       next_tokens_.addr, next_logits_.addr, draft_logits_.addr, next_max_probs_.addr);
      vk_.submitAndWait();
      downloadResults(1);
    } else if (same_sl) {
      const bool need_gather = (M_lm != M) || [&]() {
        for (int i = 0; i < M_lm; ++i) if (lm_indices[i] != i) return true;
        return false;
      }();
      if (need_gather) vk_.uploadBuffer(lm_indices_, lm_indices, M_lm * sizeof(int));
      vk_.uploadBuffer(lm_slots_, lm_slots, M_lm * sizeof(int));
      vk_.uploadBuffer(extra_pen_offs_, extra_pen_offs, M_lm * sizeof(int));
      vk_.uploadBuffer(extra_pen_cnts_, extra_pen_cnts, M_lm * sizeof(int));
      int total_ex = 0;
      for (int i = 0; i < M_lm; ++i) total_ex = std::max(total_ex, extra_pen_offs[i] + extra_pen_cnts[i]);
      if (total_ex > 0 && extra_pen_ids) {
        if (static_cast<std::size_t>(total_ex) > extra_pen_cap_) {
          vk_.destroyBuffer(extra_pen_ids_);
          extra_pen_cap_ = static_cast<std::size_t>(total_ex);
          extra_pen_ids_ = vk_.createBuffer(extra_pen_cap_ * sizeof(std::int32_t), true, false);
        }
        vk_.uploadBuffer(extra_pen_ids_, extra_pen_ids, total_ex * sizeof(std::int32_t));
      }

      vk_.beginCmd();
      encodeTransformerPass(static_cast<std::uint32_t>(M), num_splits, moe_thresh, static_cast<std::uint32_t>(moe_min_k));
      encodeLmHeadPass(static_cast<std::uint32_t>(M_lm), common_sl,
                       rep_penalty, need_gather, total_ex > 0, has_judge, need_max_prob,
                       0u, 0u, -1,
                       next_tokens_.addr, next_logits_.addr, draft_logits_.addr, next_max_probs_.addr);
      vk_.submitAndWait();
      downloadResults(M_lm);
    } else {
      vk_.beginCmd();
      encodeTransformerPass(static_cast<std::uint32_t>(M), num_splits, moe_thresh, static_cast<std::uint32_t>(moe_min_k));
      vk_.submitAndWait();

      struct SlGroup {
        ShortlistRef sl;
        std::vector<int> orig_rows;
      };
      std::vector<SlGroup> groups;
      for (int i = 0; i < M_lm; ++i) {
        bool found = false;
        for (auto& g : groups) {
          if (g.sl.ids_addr == lm_sls[i].ids_addr && g.sl.cnt == lm_sls[i].cnt) {
            g.orig_rows.push_back(i);
            found = true;
            break;
          }
        }
        if (!found) groups.push_back(SlGroup{lm_sls[i], {i}});
      }

      int total_ex = 0;
      for (int i = 0; i < M_lm; ++i) total_ex = std::max(total_ex, extra_pen_offs[i] + extra_pen_cnts[i]);
      if (total_ex > 0 && extra_pen_ids) {
        if (static_cast<std::size_t>(total_ex) > extra_pen_cap_) {
          vk_.destroyBuffer(extra_pen_ids_);
          extra_pen_cap_ = static_cast<std::size_t>(total_ex);
          extra_pen_ids_ = vk_.createBuffer(extra_pen_cap_ * sizeof(std::int32_t), true, false);
        }
        vk_.uploadBuffer(extra_pen_ids_, extra_pen_ids, total_ex * sizeof(std::int32_t));
      }

      for (const auto& g : groups) {
        const int gm = static_cast<int>(g.orig_rows.size());
        std::vector<int> g_idx(gm), g_slots(gm), g_ex_offs(gm), g_ex_cnts(gm);
        std::vector<std::int32_t> g_checks(gm, -1);
        for (int j = 0; j < gm; ++j) {
          const int r = g.orig_rows[j];
          g_idx[j] = lm_indices[r];
          g_slots[j] = lm_slots[r];
          g_ex_offs[j] = extra_pen_offs[r];
          g_ex_cnts[j] = extra_pen_cnts[r];
          if (has_judge) g_checks[j] = draft_check_toks[r];
        }
        vk_.uploadBuffer(lm_indices_, g_idx.data(), gm * sizeof(int));
        vk_.uploadBuffer(lm_slots_, g_slots.data(), gm * sizeof(int));
        vk_.uploadBuffer(extra_pen_offs_, g_ex_offs.data(), gm * sizeof(int));
        vk_.uploadBuffer(extra_pen_cnts_, g_ex_cnts.data(), gm * sizeof(int));
        if (has_judge) {
          vk_.uploadBuffer(draft_check_toks_, g_checks.data(), gm * sizeof(std::int32_t));
          std::vector<float> neg_inf(gm, -INFINITY);
          vk_.uploadBuffer(draft_logits_, neg_inf.data(), gm * sizeof(float));
        }
        const std::uint32_t single_ex_cnt = (gm == 1 && total_ex > 0) ? static_cast<std::uint32_t>(g_ex_cnts[0]) : 0u;
        if (gm == 1 && single_ex_cnt > 0u) {
          vk_.uploadBuffer(extra_pen_ids_, extra_pen_ids + g_ex_offs[0], single_ex_cnt * sizeof(std::int32_t));
        }
        vk_.beginCmd();
        encodeLmHeadPass(static_cast<std::uint32_t>(gm), g.sl,
                         rep_penalty, true, total_ex > 0, has_judge, need_max_prob,
                         static_cast<std::uint32_t>(g_slots[0]), single_ex_cnt,
                         (gm == 1 && has_judge) ? g_checks[0] : -1,
                         next_tokens_.addr, next_logits_.addr, draft_logits_.addr, next_max_probs_.addr);
        vk_.submitAndWait();

        const auto* gt = static_cast<const std::int32_t*>(next_tokens_.mapped);
        const auto* gl = static_cast<const float*>(next_logits_.mapped);
        const auto* gd = static_cast<const float*>(draft_logits_.mapped);
        const auto* gp = static_cast<const float*>(next_max_probs_.mapped);
        for (int j = 0; j < gm; ++j) {
          const int r = g.orig_rows[j];
          out_next_tokens[r] = gt[j];
          if (has_judge && out_next_logits && out_draft_logits) {
            out_next_logits[r] = gl[j];
            out_draft_logits[r] = gd[j];
          }
          if (need_max_prob && out_max_probs && gp) {
            out_max_probs[r] = gp[j];
          }
        }
        if (gm == 1 && total_ex > 0 && extra_pen_ids) {
          vk_.uploadBuffer(extra_pen_ids_, extra_pen_ids, total_ex * sizeof(std::int32_t));
        }
      }
    }
  }

  VulkanContext vk_;
  Manifest manifest_;
  ArchConfig cfg_;
  MappedDataFile mapped_;
  VulkanMoeHeader moe_hdr_{};
  bool has_moe_ = false;
  bool moe_fp16_scales_ = false;
  bool moe_fused_gu_ = false;
  std::uint32_t moe_bits_ = 4u;
  std::size_t moe_gate_q_bytes_ = 0, moe_gate_bytes_ = 0;
  std::size_t moe_up_q_bytes_ = 0, moe_up_bytes_ = 0;
  std::size_t moe_down_q_bytes_ = 0, moe_down_bytes_ = 0;
  std::size_t moe_expert_stride_ = 0, moe_layer_bytes_ = 0;
  int max_inter_ = 0;
  float residual_inv_scale_ = 1.0f;

  VkBuf emb_q4_buf_, fp16_misc_buf_, repacked_q4_buf_, repacked_s_buf_;
  std::vector<VkBuf> moe_layer_bufs_;
  VkDeviceAddress d_emb_q4_ = 0, d_emb_s_ = 0, d_cos_ = 0, d_sin_ = 0, d_final_ln_ = 0;
  VkDeviceAddress lm_rep_q4_ = 0, lm_rep_s_ = 0;
  std::vector<DeviceLayer> layers_;

  int max_seq_ = 2048;
  int kv_seq_cap_ = 0;
  std::size_t kv_slot_cap_ = 0;
  VkBuf kv_slab_;
  VkDeviceAddress d_k_slab_ = 0, d_v_slab_ = 0;
  VkBuf pref_k_ptrs_, pref_v_ptrs_, slot_pref_len_;

  VkBuf pen_bits_;
  int pen_words_per_slot_ = 0;
  std::size_t pen_bits_slots_ = 0;

  std::size_t scratch_m_ = 0, scratch_lm_ = 0, extra_pen_cap_ = 0;
  VkBuf ctrl_buf_, dec_state_;
  VkBuf in_ids_, pos_ids_, slot_ids_, kv_wpos_;
  VkBuf next_tokens_, next_logits_, next_max_probs_, draft_check_toks_, draft_logits_;
  VkBuf lm_indices_, lm_slots_, extra_pen_ids_, extra_pen_offs_, extra_pen_cnts_;
  VkBuf hidden_, normed_, lm_hidden_, qkv_, q_, attn_;
  VkBuf split_m_, split_l_, split_o_, branch_, gu_, act_;
  VkBuf q8_xq_, q8_xs_, q8_xm_;
  VkBuf moe_top_exp_, moe_top_w_, moe_tile_exp_, moe_tile_m0_, moe_tile_cnt_, moe_num_tiles_;
  VkBuf moe_sorted_tok_, moe_sorted_w_, moe_tok_cnt_, moe_tok_pos_, moe_act_h_, moe_tmp_;
  VkBuf argmax_vals_, argmax_idx_, argmax_exps_;

  bool is_intel_ = false;
  VkPipe p_repack_q4_f32_, p_repack_moe_q4_, p_repack_moe_q2_, p_gather_repack_sl_;
  VkPipe p_gather_emb_, p_rmsnorm_, p_skip_rmsnorm_, p_quant_q8_repack_;
  VkPipe p_q4_gemv_wg64_, p_q4_gemv_wg128_, p_q4_gemv_wg256_, p_q4_gemv_sk2_, p_q4_gemv_sk4_;
  VkPipe p_q4_gemm4_, p_q4_gemm8_, p_q4_gemm_dp4a4_, p_q4_gemm_dp4a8_;
  VkPipe p_rope_qknorm_kv_, p_gqa_attn_, p_gqa_reduce_, p_swiglu_;
  VkPipe p_moe_router_, p_moe_schedule_, p_moe_gu_, p_moe_down_, p_moe_reduce_skip_;
  VkPipe p_mark_pen_, p_gather_rows_, p_lm_gemv_, p_lm_gemm4_, p_lm_gemm8_, p_lm_gemm_dp4a8_, p_argmax2_;
  VkPipe p_step_prep_, p_step_finish_;

  std::list<VulkanPrefixEntry> prefix_lru_;
  std::unordered_map<std::uint64_t, ShortlistDevEntry> shortlist_cache_;
};

}  // namespace

int main(int argc, char** argv) {
  std::string device_filter;
  std::vector<std::string> pos_args;
  bool is_check = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--check") {
      is_check = true;
    } else if (arg == "--device" && i + 1 < argc) {
      device_filter = argv[++i];
    } else if (arg.rfind("--device=", 0) == 0) {
      device_filter = arg.substr(9);
    } else {
      pos_args.push_back(arg);
    }
  }

  if (is_check) {
    try {
      VulkanContext ctx(device_filter);
      VkShaderModule sm = ctx.createShaderModule(kSpv_rmsnorm, sizeof(kSpv_rmsnorm));
      VkPipe p = ctx.createPipeline(sm, sizeof(PcRmsNorm));
      ctx.destroyPipeline(p);
      ctx.destroyShaderModule(sm);
      std::cout << "GPU_RUNTIME_OK " << ctx.deviceName() << "\n";
      return 0;
    } catch (const std::exception& e) {
      std::cerr << "Vulkan check failed: " << e.what() << "\n";
      return 1;
    }
  }

  initBinaryStdio();
  if (pos_args.empty()) {
    sendStartupStatus(1, "Usage: hy-mt3-vulkan-worker <model-dir> [memLimitMb] [--device <idx|name>]");
    return 1;
  }

  std::unique_ptr<VulkanLlmEngine> engine;
  try {
    engine = std::make_unique<VulkanLlmEngine>(pos_args[0], device_filter);
    sendStartupStatus(0, engine->deviceName());
  } catch (const std::exception& e) {
    sendStartupStatus(1, e.what());
    return 1;
  }

  std::uint32_t cmd = 0;
  FrameRequest single_req;
  BatchFrameRequest batch_req;
  std::vector<std::int32_t> tokens;
  std::vector<std::vector<std::int32_t>> batch_tokens;
  while (readAnyFrameRequest(cmd, single_req, batch_req)) {
    if (cmd == 2) break;
    try {
      bool prefix_hit = false;
      std::uint32_t forward_calls = 0;
      std::uint32_t accepted_drafts = 0;
      float prefill_ms = 0.0f, decode_ms = 0.0f;
      if (cmd == 1) {
        engine->translate(single_req, tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
        sendFrameOk(tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms,
                    single_req.returnProbStats, 1.0f, 0.0f);
      } else if (cmd == 3) {
        engine->translateBatch(batch_req, batch_tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
        sendBatchFrameOk(batch_tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms,
                         batch_req.returnProbStats, nullptr, nullptr);
      }
    } catch (const std::exception& e) {
      sendFrameErr(e.what());
    }
  }
  return 0;
}
