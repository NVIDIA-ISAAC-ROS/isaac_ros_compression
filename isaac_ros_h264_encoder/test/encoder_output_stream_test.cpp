// SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <linux/videodev2.h>

#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "cuda_buffer/cuda_buffer_api.hpp"
#include "gtest/gtest.h"
#include "isaac_ros_h264_encoder/encoder_node.hpp"

namespace
{
std::mutex capture_gate_mutex;
std::future<void> * capture_gate{nullptr};
cudaError_t capture_gate_status{cudaErrorUnknown};

class DefaultStreamGate
{
public:
  DefaultStreamGate()
  {
    std::lock_guard<std::mutex> lock(capture_gate_mutex);
    capture_gate_status = cudaErrorUnknown;
    capture_gate = &wait_;
  }

  ~DefaultStreamGate() {release();}

  cudaError_t release()
  {
    {
      // Serialize disarming with callback submission before destroying its future.
      std::lock_guard<std::mutex> lock(capture_gate_mutex);
      if (released_) {return capture_gate_status;}
      capture_gate = nullptr;
      release_.set_value();
      released_ = true;
    }
    EXPECT_EQ(cudaStreamSynchronize(cudaStreamLegacy), cudaSuccess);
    return capture_gate_status;
  }

private:
  std::promise<void> release_;
  std::future<void> wait_{release_.get_future()};
  bool released_{false};
};
}  // namespace

// Forward real V4L2 operations, blocking CUDA's default stream only after NVENC
// has produced a frame. CUVID itself can use that stream during capture dequeue.
extern "C" int v4l2_ioctl(int fd, unsigned long request, ...)  // NOLINT(runtime/int): V4L2 ABI.
{
  static auto real_ioctl = reinterpret_cast<decltype(& v4l2_ioctl)>(
    dlsym(RTLD_NEXT, "v4l2_ioctl"));
  if (!real_ioctl) {
    errno = ENOSYS;
    return -1;
  }
  va_list args;
  va_start(args, request);
  void * arg = va_arg(args, void *);
  va_end(args);
  const int result = real_ioctl(fd, request, arg);
  const int saved_errno = errno;
  if (result == 0 && request == VIDIOC_DQBUF) {
    const auto * buffer = static_cast<const v4l2_buffer *>(arg);
    if (buffer->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE &&
      buffer->m.planes[0].bytesused > 0)
    {
      std::lock_guard<std::mutex> lock(capture_gate_mutex);
      if (capture_gate) {
        capture_gate_status = cudaLaunchHostFunc(cudaStreamLegacy, [](void * data) {
              static_cast<std::future<void> *>(data)->wait();
          }, capture_gate);
        capture_gate = nullptr;
      }
    }
  }
  errno = saved_errno;
  return result;
}

namespace nvidia
{
namespace isaac_ros
{
namespace h264_encoder
{

class EncoderOutputStreamTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    rclcpp::init(0, nullptr);
#if defined(__x86_64__)
    cudaDeviceProp device{};
    ASSERT_EQ(cudaGetDeviceProperties(&device, 0), cudaSuccess);
    const int compute_capability = device.major * 10 + device.minor;
    if (compute_capability == 80 || compute_capability == 90 ||
      compute_capability == 100 || compute_capability == 103)
    {
      GTEST_SKIP() << "No NVENC on " << device.name << " (compute capability " <<
        device.major << "." << device.minor << ")";
    }
#endif
    ASSERT_NE(dlsym(RTLD_NEXT, "v4l2_ioctl"), nullptr)
      << "Missing the encoder's required V4L2 implementation: " << dlerror();
    auto options = rclcpp::NodeOptions().use_intra_process_comms(true);
    options.arguments({"--ros-args", "-r", "__ns:=/encoder_output_stream_test"});
    options.parameter_overrides({{"config", "iframe_cqp"}});
    node_ = std::make_shared<EncoderNode>(options);
    publisher_ = node_->create_publisher<sensor_msgs::msg::Image>("image_raw", 1);
    rclcpp::SubscriptionOptions sub_options;
    sub_options.acceptable_buffer_backends = "any";
    subscription_ = node_->create_subscription<sensor_msgs::msg::CompressedImage>(
      "image_compressed", 1,
      [this](sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) {
        received_ = std::move(msg);
      }, sub_options);
  }

  void TearDown() override
  {
    received_.reset();
    subscription_.reset();
    publisher_.reset();
    node_.reset();
    rclcpp::shutdown();
  }

  sensor_msgs::msg::Image::UniquePtr make_image(int32_t sequence)
  {
    auto image = std::make_unique<sensor_msgs::msg::Image>();
    image->width = 320;
    image->height = 240;
    image->step = image->width;
    image->encoding = "nv12";
    image->header.stamp.sec = sequence;
    image->data = cuda_buffer_backend::allocate_buffer(image->step * image->height * 3 / 2);
    {
      auto handle = cuda_buffer_backend::from_output_buffer(image->data, cudaStreamLegacy);
      CUDA_CHECK(cudaMemset(handle.get_ptr(), sequence * 32, image->data.size()));
    }
    return image;
  }

  std::vector<uint8_t> encode_and_read(sensor_msgs::msg::Image::UniquePtr image)
  {
    const auto stamp = image->header.stamp;
    received_.reset();
    publisher_->publish(std::move(image));
    rclcpp::executors::SingleThreadedExecutor executor;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!received_ && std::chrono::steady_clock::now() < deadline) {
      executor.spin_node_some(node_);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!received_) {
      throw std::runtime_error("Encoder did not publish a bitstream");
    }
    EXPECT_EQ(received_->header.stamp, stamp);
    EXPECT_EQ(received_->format, "h264");
    return received_->data.to_vector();
  }

  std::shared_ptr<EncoderNode> node_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr publisher_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr subscription_;
  sensor_msgs::msg::CompressedImage::ConstSharedPtr received_;
};

TEST_F(EncoderOutputStreamTest, OutputCopyCompletesIndependentlyOfDefaultStream)
{
  // Initialize NVENC, all five input buffers, and CUDA readback before blocking the stream.
  for (int32_t sequence = 1; sequence <= 5; ++sequence) {
    ASSERT_FALSE(encode_and_read(make_image(sequence)).empty());
  }
  // Prepare the GPU input before arming the gate at capture dequeue.
  auto image = make_image(6);
  ASSERT_EQ(cudaStreamSynchronize(cudaStreamLegacy), cudaSuccess);

  // Destroy the gate before joining the worker if an exception interrupts the test.
  std::future<std::vector<uint8_t>> encoded;
  DefaultStreamGate gate;
  encoded = std::async(std::launch::async, [this, image = std::move(image)]() mutable {
        return encode_and_read(std::move(image));
    });
  const auto status = encoded.wait_for(std::chrono::seconds(5));
  EXPECT_EQ(gate.release(), cudaSuccess) << "Capture dequeue did not start the stream gate";
  EXPECT_EQ(status, std::future_status::ready)
    << "Output copy waited on the default stream instead of output_stream_";
  // A ready future contains the snapshot taken while the default stream was blocked.
  // Releasing that stream must not change an already-published payload. This checks
  // copy completion at publication, not the encoder's bitstream against a reference.
  const auto bytes_before_release = encoded.get();
  const auto bytes_after_release = received_->data.to_vector();
  EXPECT_EQ(bytes_before_release, bytes_after_release)
    << "Published payload changed after releasing the default stream";
  ASSERT_GE(bytes_before_release.size(), 4u);
  EXPECT_EQ(std::vector<uint8_t>(bytes_before_release.begin(), bytes_before_release.begin() + 4),
    (std::vector<uint8_t>{0, 0, 0, 1}));
}

}  // namespace h264_encoder
}  // namespace isaac_ros
}  // namespace nvidia
