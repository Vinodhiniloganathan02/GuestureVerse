
package app;

public final class AppConfig {

    private AppConfig() {
    }

    // Application details
    public static final String APP_NAME = "GestureVerse";
    public static final String VERSION = "1.0";

    // Camera settings
    public static final int CAMERA_INDEX = 0;
    public static final int FRAME_WIDTH = 640;
    public static final int FRAME_HEIGHT = 480;

    // AI model settings
    public static final String PALM_MODEL_PATH =
            "models/palm_detection_full_inf_post_192x192.onnx";
    public static final String LANDMARK_MODEL_PATH =
            "models/hand_landmark_sparse_Nx3x224x224.onnx";
    public static final float PALM_SCORE_THRESHOLD = 0.60f;
    public static final float HAND_SCORE_THRESHOLD = 0.50f;
    public static final float CONFIDENCE_THRESHOLD = 0.70f;
    public static final int STABLE_FRAMES = 5;

    // ESP32 settings
    public static final String ESP32_URL = "http://192.168.31.116";

    // MySQL settings
    public static final String DB_URL =
            "jdbc:mysql://localhost:3306/gestureverse";

    public static final String DB_USER = "root";

    public static final String DB_PASSWORD = "vinodhini297"; 
    // LED settings
    public static final int LED_COUNT = 4;
}
