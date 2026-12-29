// Shows which matrix elements the GPU gives to each thread for int8 cooperative matrices. Reads and writes nothing but its own GPU buffers.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "a.h"
#include "b.h"
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { printf("FAILED %s = %d\n", #x, r_); return 1; } } while (0)
static VkDevice dev; static VkPhysicalDevice pd;
static int mkbuf(VkDeviceSize sz, VkBuffer * b, void ** p) {
    VkBufferCreateInfo ci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO }; ci.size = sz; ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    CK(vkCreateBuffer(dev, &ci, NULL, b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, *b, &mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    const uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if (!(mr.memoryTypeBits & (1u << i)) || (mp.memoryTypes[i].propertyFlags & want) != want) continue;
        VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO }; ai.allocationSize = mr.size; ai.memoryTypeIndex = i;
        VkDeviceMemory m; CK(vkAllocateMemory(dev, &ai, NULL, &m)); CK(vkBindBufferMemory(dev, *b, m, 0));
        CK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, p)); return 0;
    }
    puts("no host memory"); return 1;
}
static const char * names[17] = {
    "A 4x16 rows, shared uint, stride 4 uints", "A rows, buffer uint, stride 4 uints", "A rows, buffer int8, stride 16 bytes",
    "A rows, shared uvec4, stride 1", "A rows, shared uint, stride 8 uints", "A rows, shared uint, stride 20 uints", "A rows, buffer uint, stride 8 uints",
    "B 16x16 columns, shared uint, stride 4 uints", "B columns, shared uvec4, stride 1", "B columns, shared uvec4, stride 2",
    "B columns, buffer int8, stride 16 bytes", "B columns, buffer uint, stride 4 uints", "B rows, buffer uint, stride 4 uints",
    "C = ones * ones (expect 16 everywhere)", "C = A * identity, shared uint", "C = A * identity, buffer int8", "C = A * identity, buffer uint" };
int main(int argc, char ** argv) {
    const int nocm = argc > 1 && !strcmp(argv[1], "selftest");
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO }; app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &app;
    VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t n = 1; vkEnumeratePhysicalDevices(inst, &n, &pd); if (!n) { puts("no device"); return 1; }
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    VkPhysicalDeviceVulkan13Features f13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, nocm ? NULL : &cf };
    VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13 };
    VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12 };
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    printf("coopmat %u int8 %u storage8 %u memmodel %u fullsubgroups %u\n", cf.cooperativeMatrix, f12.shaderInt8, f12.storageBuffer8BitAccess, f12.vulkanMemoryModel, f13.computeFullSubgroups);
    float prio = 1; VkDeviceQueueCreateInfo q = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO }; q.queueCount = 1; q.pQueuePriorities = &prio;
    uint32_t nq = 16; VkQueueFamilyProperties qf[16]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
    for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { q.queueFamilyIndex = i; break; }
    f2.features.robustBufferAccess = VK_FALSE;
    const char * ext[] = { "VK_KHR_cooperative_matrix" };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2 }; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &q;
    dci.enabledExtensionCount = nocm ? 0 : 1; dci.ppEnabledExtensionNames = ext;
    CK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue; vkGetDeviceQueue(dev, q.queueFamilyIndex, 0, &queue);
    VkBuffer b[3]; void * p[3];
    if (mkbuf(1024, &b[0], &p[0]) || mkbuf(256, &b[1], &p[1]) || mkbuf(2048, &b[2], &p[2])) return 1;
    memset(p[1], 0, 256); for (int i = 0; i < 16; i++) ((char *) p[1])[i * 17] = 1;
    VkDescriptorSetLayoutBinding lb[3]; VkDescriptorBufferInfo bi[3]; VkWriteDescriptorSet w[3];
    for (int i = 0; i < 3; i++) lb[i] = (VkDescriptorSetLayoutBinding) { i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO }; li.bindingCount = 3; li.pBindings = lb;
    VkDescriptorSetLayout dl; CK(vkCreateDescriptorSetLayout(dev, &li, NULL, &dl));
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO }; pli.setLayoutCount = 1; pli.pSetLayouts = &dl;
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO }; dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dp));
    VkDescriptorSetAllocateInfo dsi = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dp, 1, &dl };
    VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dsi, &ds));
    for (int i = 0; i < 3; i++) { bi[i] = (VkDescriptorBufferInfo) { b[i], 0, VK_WHOLE_SIZE };
        w[i] = (VkWriteDescriptorSet) { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[i], NULL }; }
    vkUpdateDescriptorSets(dev, 3, w, 0, NULL);
    VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smi.codeSize = nocm ? b_spv_len : a_spv_len; smi.pCode = (nocm ? b_spv : a_spv);
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &smi, NULL, &sm));
    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO }; cpi.queueFamilyIndex = q.queueFamilyIndex;
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpi, NULL, &cp));
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    int * out = p[2]; signed char * in = p[0];
    for (uint32_t mode = 0; mode < (nocm ? 1 : 17); mode++) {
        VkSpecializationMapEntry me = { 0, 0, 4 }; VkSpecializationInfo si = { 1, &me, 4, &mode };
        VkComputePipelineCreateInfo pi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pi.stage.module = sm; pi.stage.pName = "main"; pi.stage.pSpecializationInfo = &si; pi.layout = pl; pi.basePipelineIndex = -1;
        if (!nocm && f13.computeFullSubgroups) pi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        VkPipeline pipe; VkResult r = vkCreateComputePipelines(dev, NULL, 1, &pi, NULL, &pipe);
        printf("\nmode %u: %s\n", mode, nocm ? "selftest" : names[mode]);
        if (r != VK_SUCCESS) { printf("pipeline failed %d\n", r); continue; }
        static int res[2][512];
        for (int run = 0; run < 2; run++) { // the byte index is split in two runs: low 7 bits, then the rest
            for (int i = 0; i < 1024; i++) in[i] = run ? i >> 7 : i & 127;
            for (int i = 0; i < 512; i++) out[i] = -999;
            VkCommandBufferBeginInfo bb = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; CK(vkBeginCommandBuffer(cb, &bb));
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
            vkCmdDispatch(cb, 1, 1, 1);
            VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT };
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            CK(vkEndCommandBuffer(cb));
            VkSubmitInfo su = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; su.commandBufferCount = 1; su.pCommandBuffers = &cb;
            CK(vkQueueSubmit(queue, 1, &su, NULL)); CK(vkQueueWaitIdle(queue));
            memcpy(res[run], out, sizeof(res[run]));
        }
        for (int i = 0; i < 16; i++) {
            const int len = res[0][256 + i]; printf("  thread %2d len %d:", i, len);
            for (int e = 0; e < len && e < 16; e++) {
                const int lo = res[0][i * 16 + e], hi = res[1][i * 16 + e];
                if (mode == 13) printf(" %d", lo); else printf(" %d", lo + 128 * hi);
            }
            puts("");
        }
        vkDestroyPipeline(dev, pipe, NULL);
    }
    puts("\nEach number is the byte offset that the element was read from (mode 13: the sum itself).");
    return 0;
}
