#include <iostream>

#include "rkvision/common/video_types.h"
#include "rkvision/common/image_types.h"
#include "rkvision/common/detection_types.h"

int main()
{
    rkvision::EncodedPacket packet;
    rkvision::DmaFrame frame;
    rkvision::ObbDetection detection;

    std::cout << "RK3588 Vision Project Started!" << std::endl;

    std::cout << "packet size: "
              << packet.data.size()
              << std::endl;

    std::cout << "frame fd: "
              << frame.dma_fd
              << std::endl;

    std::cout << "class id: "
              << detection.class_id
              << std::endl;

    return 0;
}