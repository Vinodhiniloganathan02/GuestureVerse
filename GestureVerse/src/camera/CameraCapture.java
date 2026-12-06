 
package camera;

import app.AppConfig;
import org.opencv.core.Mat;
import org.opencv.videoio.VideoCapture;
import org.opencv.videoio.Videoio;

public class CameraCapture {

    static {
        System.load("C:\\Users\\lvino\\Downloads\\opencv\\build\\java\\x64\\opencv_java4140.dll");
    }

    private VideoCapture camera;

    public void startCamera() {

        camera = new VideoCapture(AppConfig.CAMERA_INDEX);

        camera.set(Videoio.CAP_PROP_FRAME_WIDTH, AppConfig.FRAME_WIDTH);
        camera.set(Videoio.CAP_PROP_FRAME_HEIGHT, AppConfig.FRAME_HEIGHT);

        if (!camera.isOpened()) {
            throw new RuntimeException("Unable to open laptop camera");
        }

        System.out.println("Camera Started Successfully");
    }

    public Mat captureFrame() {

        if (camera == null || !camera.isOpened()) {
            throw new IllegalStateException("Camera is not started");
        }

        Mat frame = new Mat();

        if (!camera.read(frame) || frame.empty()) {
            frame.release();
            return null;
        }

        return frame;
    }

    public void stopCamera() {

        if (camera != null) {
            camera.release();
            camera = null;
        }

        System.out.println("Camera Stopped");
    }

    public boolean isCameraOpen() {
        return camera != null && camera.isOpened();
    }
}
