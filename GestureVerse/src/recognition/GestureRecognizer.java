 
package recognition;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import app.AppConfig;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.RotatedRect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

public class GestureRecognizer implements AutoCloseable {

    private static final int PALM_INPUT_SIZE = 192;
    private static final int LANDMARK_INPUT_SIZE = 224;
    private static final int NUM_LANDMARKS = 21;

    private static final String PALM_INPUT_NAME = "input";
    private static final String PALM_OUTPUT_NAME =
            "pdscore_boxx_boxy_boxsize_kp0x_kp0y_kp2x_kp2y";

    private static final String LANDMARK_INPUT_NAME = "input";
    private static final String LANDMARK_XYZ_OUTPUT = "xyz_x21";
    private static final String LANDMARK_SCORE_OUTPUT = "hand_score";

    private OrtEnvironment environment;
    private OrtSession palmSession;
    private OrtSession landmarkSession;

    public record RecognitionResult(
            GestureType gesture,
            float confidence,
            float[][] landmarks
    ) {
        public static RecognitionResult unknown() {
            return new RecognitionResult(GestureType.UNKNOWN, 0.0f, null);
        }
    }

    private record PalmRect(
            int cx,
            int cy,
            int width,
            int height,
            double degree
    ) {
    }

    private record PreprocessResult(
            float[] chwData,
            float resizeScaleW,
            float resizeScaleH,
            int halfPadW,
            int halfPadH
    ) {
    }

    public void loadModel() {
        try {
            environment = OrtEnvironment.getEnvironment();

            try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
                palmSession = environment.createSession(
                        AppConfig.PALM_MODEL_PATH, options);
                landmarkSession = environment.createSession(
                        AppConfig.LANDMARK_MODEL_PATH, options);
            }

            System.out.println("AI Models Loaded Successfully");

        } catch (Exception e) {
            try {
                close();
            } catch (Exception ignored) {
            }
            throw new RuntimeException("Unable to load AI models", e);
        }
    }

    public GestureType predict(Mat frame) {
        return recognize(frame).gesture();
    }

    public RecognitionResult recognize(Mat frame) {
        if (palmSession == null || landmarkSession == null) {
            throw new IllegalStateException("AI models are not loaded");
        }
        if (frame == null || frame.empty()) {
            return RecognitionResult.unknown();
        }

        try {
            List<PalmRect> palms = detectPalms(frame);
            if (palms.isEmpty()) {
                return RecognitionResult.unknown();
            }

            return detectBestHandAndClassify(frame, palms);
        } catch (OrtException e) {
            throw new RuntimeException("Gesture recognition inference failed", e);
        }
    }

    private List<PalmRect> detectPalms(Mat frame) throws OrtException {
        int frameHeight = frame.rows();
        int frameWidth = frame.cols();
        int squareStandardSize = Math.max(frameHeight, frameWidth);
        int squarePaddingHalfSize = Math.abs(frameHeight - frameWidth) / 2;
        float whRatio = (float) frameWidth / frameHeight;

        PreprocessResult prep = preprocessImage(
                frame, PALM_INPUT_SIZE, PALM_INPUT_SIZE);
        long[] shape = {1, 3, PALM_INPUT_SIZE, PALM_INPUT_SIZE};

        try (OnnxTensor inputTensor = OnnxTensor.createTensor(
                environment, FloatBuffer.wrap(prep.chwData()), shape);
             OrtSession.Result result = palmSession.run(
                     Collections.singletonMap(PALM_INPUT_NAME, inputTensor))) {

            float[][] boxes = (float[][]) result.get(PALM_OUTPUT_NAME)
                    .orElseThrow(() -> new IllegalStateException(
                            "Missing palm output: " + PALM_OUTPUT_NAME))
                    .getValue();

            List<PalmRect> palms = new ArrayList<>();
            if (boxes == null) {
                return palms;
            }

            for (float[] box : boxes) {
                float pdScore = box[0];
                float boxX = box[1];
                float boxY = box[2];
                float boxSize = box[3];
                float kp0X = box[4];
                float kp0Y = box[5];
                float kp2X = box[6];
                float kp2Y = box[7];

                if (pdScore <= AppConfig.PALM_SCORE_THRESHOLD || boxSize <= 0.0f) {
                    continue;
                }

                double kp02X = kp2X - kp0X;
                double kp02Y = kp2Y - kp0Y;
                double sqnRrSize = 2.9 * boxSize;
                double rotation = 0.5 * Math.PI - Math.atan2(-kp02Y, kp02X);
                rotation = normalizeRadians(rotation);

                double sqnRrCenterX = boxX + 0.5 * boxSize * Math.sin(rotation);
                double sqnRrCenterY = boxY - 0.5 * boxSize * Math.cos(rotation);

                if (frameWidth >= frameHeight) {
                    sqnRrCenterY = (sqnRrCenterY * squareStandardSize
                            - squarePaddingHalfSize) / frameHeight;
                } else {
                    sqnRrCenterX = (sqnRrCenterX * squareStandardSize
                            - squarePaddingHalfSize) / frameWidth;
                }

                int cx = (int) (sqnRrCenterX * frameWidth);
                int cy = (int) (sqnRrCenterY * frameHeight);
                int xmin = Math.max(0,
                        (int) ((sqnRrCenterX - (sqnRrSize / 2.0)) * frameWidth));
                int xmax = Math.min(frameWidth,
                        (int) ((sqnRrCenterX + (sqnRrSize / 2.0)) * frameWidth));
                int ymin = Math.max(0,
                        (int) ((sqnRrCenterY - (sqnRrSize * whRatio / 2.0))
                                * frameHeight));
                int ymax = Math.min(frameHeight,
                        (int) ((sqnRrCenterY + (sqnRrSize * whRatio / 2.0))
                                * frameHeight));

                int rectW = xmax - xmin;
                int rectH = ymax - ymin;
                if (rectW <= 1 || rectH <= 1) {
                    continue;
                }

                palms.add(new PalmRect(
                        cx, cy, rectW, rectH, Math.toDegrees(rotation)));
            }

            return palms;
        }
    }

    private RecognitionResult detectBestHandAndClassify(
            Mat frame, List<PalmRect> palms) throws OrtException {

        List<Mat> croppedHands = new ArrayList<>(palms.size());
        List<PreprocessResult> preprocessed = new ArrayList<>(palms.size());

        try {
            for (PalmRect rect : palms) {
                Mat crop = rotateAndCropPalm(frame, rect);
                croppedHands.add(crop);
                preprocessed.add(preprocessImage(
                        crop, LANDMARK_INPUT_SIZE, LANDMARK_INPUT_SIZE));
            }

            int batchSize = croppedHands.size();
            int singleTensorLen = 3 * LANDMARK_INPUT_SIZE * LANDMARK_INPUT_SIZE;
            float[] batchInput = new float[batchSize * singleTensorLen];
            for (int i = 0; i < batchSize; i++) {
                System.arraycopy(
                        preprocessed.get(i).chwData(), 0,
                        batchInput, i * singleTensorLen, singleTensorLen);
            }

            long[] shape = {
                    batchSize, 3, LANDMARK_INPUT_SIZE, LANDMARK_INPUT_SIZE
            };

            try (OnnxTensor inputTensor = OnnxTensor.createTensor(
                    environment, FloatBuffer.wrap(batchInput), shape);
                 OrtSession.Result result = landmarkSession.run(
                         Collections.singletonMap(
                                 LANDMARK_INPUT_NAME, inputTensor))) {

                float[][] xyzBatch = (float[][]) result.get(LANDMARK_XYZ_OUTPUT)
                        .orElseThrow(() -> new IllegalStateException(
                                "Missing landmark output: " + LANDMARK_XYZ_OUTPUT))
                        .getValue();
                float[][] handScores = (float[][]) result.get(LANDMARK_SCORE_OUTPUT)
                        .orElseThrow(() -> new IllegalStateException(
                                "Missing score output: " + LANDMARK_SCORE_OUTPUT))
                        .getValue();

                int bestIdx = -1;
                float bestScore = AppConfig.HAND_SCORE_THRESHOLD;
                for (int i = 0; i < batchSize; i++) {
                    float score = handScores[i][0];
                    if (score > bestScore) {
                        bestScore = score;
                        bestIdx = i;
                    }
                }

                if (bestIdx < 0) {
                    return RecognitionResult.unknown();
                }

                float[][] frameLandmarks = mapLandmarksToFrame(
                        xyzBatch[bestIdx],
                        croppedHands.get(bestIdx).cols(),
                        croppedHands.get(bestIdx).rows(),
                        preprocessed.get(bestIdx),
                        palms.get(bestIdx));

                GestureType gesture = classifyLandmarks(frameLandmarks);
                float confidence = Math.max(0.0f, Math.min(1.0f, bestScore));
                return new RecognitionResult(gesture, confidence, frameLandmarks);
            }
        } finally {
            for (Mat crop : croppedHands) {
                crop.release();
            }
        }
    }

    private Mat rotateAndCropPalm(Mat frame, PalmRect rect) {
        int width = frame.cols();
        int height = frame.rows();
        int padSize = ((int) Math.sqrt((double) width * width + (double) height * height) + 2) * 2;
        int padTop = (padSize - height) / 2;
        int padBottom = padSize - height - padTop;
        int padLeft = (padSize - width) / 2;
        int padRight = padSize - width - padLeft;

        Mat padded = new Mat();
        Mat uprightCrop = null;
        Mat rotMatrix = null;
        Mat rotated = new Mat();
        Mat submat = null;

        try {
            Core.copyMakeBorder(
                    frame, padded,
                    padTop, padBottom, padLeft, padRight,
                    Core.BORDER_CONSTANT, new Scalar(0, 0, 0));

            double paddedCx = rect.cx() + padLeft;
            double paddedCy = rect.cy() + padTop;

            RotatedRect rotatedRect = new RotatedRect(
                    new Point(paddedCx, paddedCy),
                    new Size(rect.width(), rect.height()),
                    rect.degree());
            Point[] vertices = new Point[4];
            rotatedRect.points(vertices);

            int minX = Integer.MAX_VALUE;
            int maxX = Integer.MIN_VALUE;
            int minY = Integer.MAX_VALUE;
            int maxY = Integer.MIN_VALUE;
            for (Point p : vertices) {
                int px = (int) p.x;
                int py = (int) p.y;
                minX = Math.min(minX, px);
                maxX = Math.max(maxX, px);
                minY = Math.min(minY, py);
                maxY = Math.max(maxY, py);
            }

            int boxCx = (minX + maxX) / 2;
            int boxCy = (minY + maxY) / 2;
            int boxW = Math.max(1, maxX - minX);
            int boxH = Math.max(1, maxY - minY);

            int cropX1 = Math.max(0, boxCx - boxW / 2);
            int cropY1 = Math.max(0, boxCy - boxH / 2);
            int cropX2 = Math.min(padded.cols(), cropX1 + boxW);
            int cropY2 = Math.min(padded.rows(), cropY1 + boxH);
            uprightCrop = padded.submat(cropY1, cropY2, cropX1, cropX2);

            int uw = uprightCrop.cols();
            int uh = uprightCrop.rows();
            Point imageCenter = new Point(uw / 2.0, uh / 2.0);
            rotMatrix = Imgproc.getRotationMatrix2D(
                    imageCenter, (int) rect.degree(), 1.0);
            double absCos = Math.abs(rotMatrix.get(0, 0)[0]);
            double absSin = Math.abs(rotMatrix.get(0, 1)[0]);
            int boundW = Math.max(1, (int) (uh * absSin + uw * absCos));
            int boundH = Math.max(1, (int) (uh * absCos + uw * absSin));
            rotMatrix.put(0, 2,
                    rotMatrix.get(0, 2)[0] + boundW / 2.0 - imageCenter.x);
            rotMatrix.put(1, 2,
                    rotMatrix.get(1, 2)[0] + boundH / 2.0 - imageCenter.y);

            Imgproc.warpAffine(
                    uprightCrop, rotated, rotMatrix, new Size(boundW, boundH));

            int rotCx = rotated.cols() / 2;
            int rotCy = rotated.rows() / 2;
            int rx1 = Math.max(0, rotCx - rect.width() / 2);
            int ry1 = Math.max(0, rotCy - rect.height() / 2);
            int rx2 = Math.min(rotated.cols(), rx1 + rect.width());
            int ry2 = Math.min(rotated.rows(), ry1 + rect.height());

            submat = rotated.submat(ry1, ry2, rx1, rx2);
            return submat.clone();
        } finally {
            if (submat != null) {
                submat.release();
            }
            rotated.release();
            if (rotMatrix != null) {
                rotMatrix.release();
            }
            if (uprightCrop != null) {
                uprightCrop.release();
            }
            padded.release();
        }
    }

    private PreprocessResult preprocessImage(
            Mat bgrImage, int targetWidth, int targetHeight) {

        int imageHeight = bgrImage.rows();
        int imageWidth = bgrImage.cols();
        double ash = (double) targetHeight / imageHeight;
        double asw = (double) targetWidth / imageWidth;
        double scale = Math.min(asw, ash);

        int resizedWidth = Math.max(1, (int) (imageWidth * scale));
        int resizedHeight = Math.max(1, (int) (imageHeight * scale));

        int startH = Math.max(0, (targetHeight - resizedHeight) / 2);
        int startW = Math.max(0, (targetWidth - resizedWidth) / 2);

        Mat resized = new Mat();
        Mat paddedBgr = Mat.zeros(targetHeight, targetWidth, CvType.CV_8UC3);
        Mat paddedRgb = new Mat();
        Mat roi = null;

        try {
            Imgproc.resize(
                    bgrImage, resized, new Size(resizedWidth, resizedHeight));
            roi = paddedBgr.submat(
                    startH, startH + resizedHeight,
                    startW, startW + resizedWidth);
            resized.copyTo(roi);

            Imgproc.cvtColor(paddedBgr, paddedRgb, Imgproc.COLOR_BGR2RGB);

            int planeSize = targetWidth * targetHeight;
            byte[] rgbBytes = new byte[planeSize * 3];
            paddedRgb.get(0, 0, rgbBytes);

            float[] chwData = new float[planeSize * 3];
            for (int i = 0; i < planeSize; i++) {
                int rgbIdx = i * 3;
                chwData[i] = (rgbBytes[rgbIdx] & 0xFF) / 255.0f;
                chwData[planeSize + i] = (rgbBytes[rgbIdx + 1] & 0xFF) / 255.0f;
                chwData[2 * planeSize + i] = (rgbBytes[rgbIdx + 2] & 0xFF) / 255.0f;
            }

            float resizeScaleW = (float) resizedWidth / imageWidth;
            float resizeScaleH = (float) resizedHeight / imageHeight;
            return new PreprocessResult(
                    chwData, resizeScaleW, resizeScaleH, startW, startH);
        } finally {
            if (roi != null) {
                roi.release();
            }
            paddedRgb.release();
            paddedBgr.release();
            resized.release();
        }
    }

    private float[][] mapLandmarksToFrame(
            float[] xyz,
            int cropWidth,
            int cropHeight,
            PreprocessResult prep,
            PalmRect rect) {

        Point center = new Point(cropWidth / 2.0, cropHeight / 2.0);
        Mat invRot = Imgproc.getRotationMatrix2D(
                center, -(int) rect.degree(), 1.0);

        try {
            double absCos = Math.abs(invRot.get(0, 0)[0]);
            double absSin = Math.abs(invRot.get(0, 1)[0]);
            int boundW = (int) (cropHeight * absSin + cropWidth * absCos);
            int boundH = (int) (cropHeight * absCos + cropWidth * absSin);

            double m00 = invRot.get(0, 0)[0];
            double m01 = invRot.get(0, 1)[0];
            double m02 = invRot.get(0, 2)[0] + boundW / 2.0 - center.x;

            double m10 = invRot.get(1, 0)[0];
            double m11 = invRot.get(1, 1)[0];
            double m12 = invRot.get(1, 2)[0] + boundH / 2.0 - center.y;

            double halfBoundW = boundW / 2.0;
            double halfBoundH = boundH / 2.0;

            float[][] landmarks = new float[NUM_LANDMARKS][3];
            for (int k = 0; k < NUM_LANDMARKS; k++) {
                double lx = (xyz[3 * k] - prep.halfPadW()) / prep.resizeScaleW();
                double ly = (xyz[3 * k + 1] - prep.halfPadH()) / prep.resizeScaleH();

                float frameX = (float) (m00 * lx + m01 * ly + m02
                        + rect.cx() - halfBoundW);
                float frameY = (float) (m10 * lx + m11 * ly + m12
                        + rect.cy() - halfBoundH);
                float frameZ = xyz[3 * k + 2];

                landmarks[k][0] = frameX;
                landmarks[k][1] = frameY;
                landmarks[k][2] = frameZ;
            }

            return landmarks;
        } finally {
            invRot.release();
        }
    }

    private GestureType classifyLandmarks(float[][] lm) {
        if (lm == null || lm.length < NUM_LANDMARKS) {
            return GestureType.UNKNOWN;
        }

        float palmSize = distance2D(lm[0], lm[9]);
        if (palmSize < 1e-3f) {
            return GestureType.UNKNOWN;
        }

        boolean indexOpen = isFingerExtended(lm, 5, 6, 8);
        boolean middleOpen = isFingerExtended(lm, 9, 10, 12);
        boolean ringOpen = isFingerExtended(lm, 13, 14, 16);
        boolean pinkyOpen = isFingerExtended(lm, 17, 18, 20);

        if (indexOpen && middleOpen && ringOpen && pinkyOpen) {
            return GestureType.OPEN_PALM;
        }
        if (indexOpen && !middleOpen && !ringOpen && !pinkyOpen) {
            return GestureType.ONE_FINGER;
        }
        if (indexOpen && middleOpen && !ringOpen && !pinkyOpen) {
            return GestureType.TWO_FINGERS;
        }
        if (indexOpen && middleOpen && ringOpen && !pinkyOpen) {
            return GestureType.THREE_FINGERS;
        }

        if (!indexOpen && !middleOpen && !ringOpen && !pinkyOpen) {
            boolean thumbExtended =
                    distance2D(lm[4], lm[5]) > palmSize * 0.45f
                    && distance2D(lm[4], lm[2]) > palmSize * 0.35f
                    && distance2D(lm[4], lm[0]) > distance2D(lm[3], lm[0]) * 1.05f;

            if (thumbExtended) {
                float dx = lm[4][0] - lm[2][0];
                float dy = lm[4][1] - lm[2][1];
                boolean verticalDominant =
                        Math.abs(dy) > Math.abs(dx) * 0.80f
                        && Math.abs(dy) > palmSize * 0.25f;

                if (verticalDominant) {
                    if (dy < 0.0f && lm[4][1] < lm[5][1]) {
                        return GestureType.THUMBS_UP;
                    }
                    if (dy > 0.0f && lm[4][1] > lm[5][1]) {
                        return GestureType.THUMBS_DOWN;
                    }
                }
            }
        }

        return GestureType.UNKNOWN;
    }

    private static boolean isFingerExtended(
            float[][] lm, int mcpIdx, int pipIdx, int tipIdx) {
        float wristToTip = distance2D(lm[0], lm[tipIdx]);
        float wristToPip = distance2D(lm[0], lm[pipIdx]);
        float mcpToTip = distance2D(lm[mcpIdx], lm[tipIdx]);
        float mcpToPip = distance2D(lm[mcpIdx], lm[pipIdx]);

        return wristToTip > wristToPip * 1.08f
                && mcpToTip > mcpToPip * 1.10f;
    }

    private static float distance2D(float[] a, float[] b) {
        float dx = a[0] - b[0];
        float dy = a[1] - b[1];
        return (float) Math.hypot(dx, dy);
    }

    private static double normalizeRadians(double angle) {
        return angle - 2.0 * Math.PI * Math.floor((angle + Math.PI) / (2.0 * Math.PI));
    }

    @Override
    public void close() throws Exception {
        Exception firstException = null;

        if (palmSession != null) {
            try {
                palmSession.close();
            } catch (Exception e) {
                firstException = e;
            } finally {
                palmSession = null;
            }
        }

        if (landmarkSession != null) {
            try {
                landmarkSession.close();
            } catch (Exception e) {
                if (firstException == null) {
                    firstException = e;
                }
            } finally {
                landmarkSession = null;
            }
        }

        if (firstException != null) {
            throw firstException;
        }
    }
}
