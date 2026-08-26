#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <fstream>

#include "rkvision/common/video_types.h"

#include "rkvision/media/ffmpeg_file_source.h"

#include "rkvision/decoder/mpp_decoder.h"

#include "rkvision/image/rga_preprocessor.h"

#include "rkvision/inference/rknn_runtime.h"

#include "rkvision/inference/yolo/yolo_model_inspector.h"

#include "rkvision/inference/yolo/yolov11_adapter.h"

#include "rkvision/inference/yolo/yolo_postprocessor.h"

#include "rkvision/visualization/detection_visualizer.h"

using namespace rkvision;



static bool processFrame(
    const DmaFrame& frame,
    RgaPreprocessor& rga,
    RknnRuntime& runtime,
    const YoloModelDescriptor& descriptor,
    float threshold,
    int frame_index)
{
    TensorImage input;

    LetterboxInfo letterbox;



    if (!rga.letterboxToRgb(
            frame,
            descriptor.input_width,
            descriptor.input_height,
            input,
            letterbox))
    {
        std::cerr
            << "[TEST] letterbox failed\n";

        return false;
    }


    /*
    * 这里保存
    */
    if(frame_index == 700)
    {
        std::ofstream ofs(
            "debug_input_f700.ppm",
            std::ios::binary
        );


        ofs
            << "P6\n"
            << input.width
            << " "
            << input.height
            << "\n255\n";


        ofs.write(
            reinterpret_cast<char*>(
                input.data.data()
            ),
            input.data.size()
        );


        ofs.close();


        std::cout
            << "[DEBUG] saved "
            << input.width
            << "x"
            << input.height
            << "\n";


    size_t offset =
        140 * 640 * 3;

    std::cout
        << "[DEBUG PIXEL CONTENT] "
        << (int)input.data[offset + 0]
        << " "
        << (int)input.data[offset + 1]
        << " "
        << (int)input.data[offset + 2]
        << " "
        << (int)input.data[offset + 3]
        << " "
        << (int)input.data[offset + 4]
        << " "
        << (int)input.data[offset + 5]
        << "\n";
    }






    std::vector<RawTensor> outputs;


    if (!runtime.run(
            input,
            outputs))
    {
        std::cerr
            << "[TEST] RKNN run failed\n";

        return false;
    }



    YoloV11Adapter decoder;


    std::vector<YoloCandidate> candidates;


    std::string error;



    if (!decoder.decode(
            descriptor,
            outputs,
            threshold,
            candidates,
            error))
    {
        std::cerr
            << "[TEST] decode failed: "
            << error
            << '\n';

        return false;
    }

    YoloPostprocessConfig post_cfg;
    post_cfg.conf_threshold = threshold;
    post_cfg.nms_threshold = 0.45f;
    post_cfg.max_detections = 100;

    auto detections =
        YoloPostprocessor::processObb(
            candidates,
            letterbox,
            post_cfg);



    std::sort(
        candidates.begin(),
        candidates.end(),
        [](const auto& a, const auto& b)
        {
            return a.score > b.score;
        }
    );



    std::cout
        << "\n========== FRAME "
        << frame_index
        << " ==========\n";



    std::cout
        << "letterbox:"
        << " scale="
        << letterbox.scale
        << " pad=("
        << letterbox.pad_x
        << ","
        << letterbox.pad_y
        << ")\n";



    std::cout
        << "candidates="
        << candidates.size()
        << " threshold="
        << threshold
        << "\n";

    std::cout << "detections after OBB NMS="
            << detections.size() << '\n';

    for (size_t i = 0; i < detections.size(); ++i) {
        const auto& d = detections[i];

        std::cout
            << "[" << i << "]"
            << " class=" << d.class_id
            << " score=" << d.score
            << " cx=" << d.cx
            << " cy=" << d.cy
            << " w=" << d.width
            << " h=" << d.height
            << " angle=" << d.angle
            << '\n';
    }

    std::cout
        << std::fixed
        << std::setprecision(3);



    size_t show_count =
        std::min<size_t>(
            candidates.size(),
            10
        );



    for(size_t i = 0;
        i < show_count;
        i++)
    {
        const auto& c =
            candidates[i];


        std::cout
            << "[" << i << "] "
            << "class="
            << c.class_id
            << " score="
            << c.score
            << " cx="
            << c.cx
            << " cy="
            << c.cy
            << " w="
            << c.width
            << " h="
            << c.height
            << " angle="
            << c.angle
            << "\n";
    }



    return true;
}





int main(
    int argc,
    char* argv[])
{

    if(argc < 3 || argc > 4)
    {
        std::cerr
            << "Usage:\n"
            << "./test_yolov11_decode "
            << "<model.rknn> "
            << "<video.mp4> "
            << "[threshold]\n";

        return 1;
    }



    const float threshold =
        argc == 4
        ?
        std::stof(argv[3])
        :
        0.25f;



    /*
     * YOLO 模型配置
     */

    YoloModelConfig config;


    config.model_path =
        argv[1];


    config.version =
        YoloVersion::YOLOv11;


    config.task =
        YoloTask::OBB;


    config.output_type =
        YoloOutputType::NoHead;


    config.schema =
        YoloOutputSchema::Auto;


    config.reg_max =
        16;



    /*
     * RKNN Runtime
     */

    RknnRuntime runtime;


    if(!runtime.load(
            config.model_path))
    {
        return 1;
    }



    /*
     * 分析模型输出结构
     */

    YoloModelDescriptor descriptor;


    std::string error;


    if(!YoloModelInspector::inspect(
            config,
            runtime.modelInfo(),
            descriptor,
            error))
    {
        std::cerr
            << "[TEST] model inspect failed: "
            << error
            << "\n";

        return 1;
    }



    if(descriptor.schema !=
       YoloOutputSchema::SplitDflClassAngle)
    {
        std::cerr
            << "[TEST] only SplitDflClassAngle "
            << "is supported\n";

        return 1;
    }




    /*
     * MP4 File Source
     */

    FfmpegFileSource source;



    if(!source.open(
            argv[2]))
    {
        std::cerr
            << "[TEST] open video failed\n";

        return 1;
    }



    /*
     * MPP Decoder
     */

    MppDecoder decoder;



    if(!decoder.open(
            source.codec()))
    {
        return 1;
    }



    /*
     * RGA
     */

    RgaPreprocessor rga;



    int frame_count = 0;

    int packet_count = 0;



    constexpr int MAX_FRAMES = 750;



    while(true)
    {

        EncodedPacket packet;



        if(!source.read(
                packet))
        {
            break;
        }



        packet_count++;



        /*
         * MPP输入
         */

        while(!decoder.send(
                packet))
        {

            DmaFrame frame;


            while(decoder.receive(
                    frame))
            {

                frame_count++;


                processFrame(
                    frame,
                    rga,
                    runtime,
                    descriptor,
                    threshold,
                    frame_count
                );


                if(frame_count >= MAX_FRAMES)
                    goto finish;
            }


            std::this_thread::sleep_for(
                std::chrono::milliseconds(1)
            );
        }



        /*
         * 取已经完成解码的帧
         */

        while(true)
        {

            DmaFrame frame;


            if(!decoder.receive(
                    frame))
                break;



            frame_count++;


            processFrame(
                frame,
                rga,
                runtime,
                descriptor,
                threshold,
                frame_count
            );



            if(frame_count >= MAX_FRAMES)
                goto finish;
        }

    }



finish:


    std::cout
        << "\n========== RESULT ==========\n";


    std::cout
        << "packets="
        << packet_count
        << "\n";


    std::cout
        << "frames="
        << frame_count
        << "\n";



    return 0;
}