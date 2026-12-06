 
package ui;

import camera.CameraCapture;
import database.DatabaseManager;
import device.ESP32Client;
import device.LEDPattern;
import javafx.animation.AnimationTimer;
import javafx.application.Application;
import javafx.application.Platform;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.Label;
import javafx.scene.image.Image;
import javafx.scene.image.ImageView;
import javafx.scene.layout.HBox;
import javafx.scene.layout.VBox;
import javafx.stage.Stage;
import org.opencv.core.Mat;
import org.opencv.core.MatOfByte;
import org.opencv.imgcodecs.Imgcodecs;
import recognition.GestureEvent;
import recognition.GestureProcessor;
import recognition.GestureRecognizer;
import recognition.GestureType;

import java.io.ByteArrayInputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public class GestureVerseUI extends Application {

    private final CameraCapture camera = new CameraCapture();
    private final GestureRecognizer recognizer = new GestureRecognizer();
    private final GestureProcessor processor = new GestureProcessor();
    private final DatabaseManager databaseManager = new DatabaseManager();
    private final ESP32Client esp32Client = new ESP32Client();

    private final ExecutorService inferenceExecutor =
            Executors.newSingleThreadExecutor(r -> {
                Thread t = new Thread(r, "gesture-inference");
                t.setDaemon(true);
                return t;
            });

    private final ExecutorService dbExecutor =
            Executors.newSingleThreadExecutor(r -> {
                Thread t = new Thread(r, "gesture-db");
                t.setDaemon(true);
                return t;
            });

    private final AtomicBoolean inferenceBusy = new AtomicBoolean(false);
    private volatile boolean modelsLoaded = false;
    private volatile boolean dbConnected = false;
    private volatile boolean running = false;

    private Label cameraStatus;
    private Label gestureLabel;
    private Label confidenceLabel;
    private Label espStatus;
    private Label dbStatus;

    private ImageView cameraView;
    private AnimationTimer cameraTimer;

    @Override
    public void start(Stage stage) {

        Label title = new Label("GestureVerse");
        title.setStyle("-fx-font-size: 28px; -fx-font-weight: bold;");

        cameraStatus = new Label("Camera: Not Started");
        gestureLabel = new Label("Gesture: Waiting...");
        confidenceLabel = new Label("Confidence: 0%");
        espStatus = new Label("ESP32: Disconnected");
        dbStatus = new Label("Database: Disconnected");

        cameraView = new ImageView();
        cameraView.setFitWidth(480);
        cameraView.setFitHeight(320);
        cameraView.setPreserveRatio(true);

        Button startButton = new Button("Start");
        Button stopButton = new Button("Stop");

        startButton.setOnAction(e -> startSystem());
        stopButton.setOnAction(e -> stopCameraFeed());

        HBox buttons = new HBox(15, startButton, stopButton);
        buttons.setAlignment(Pos.CENTER);

        VBox root = new VBox(
                14,
                title,
                cameraView,
                cameraStatus,
                gestureLabel,
                confidenceLabel,
                espStatus,
                dbStatus,
                buttons
        );

        root.setAlignment(Pos.CENTER);
        root.setPadding(new Insets(20));
        root.setStyle("-fx-background-color: #f2f4f8;");

        Scene scene = new Scene(root, 600, 680);

        stage.setTitle("GestureVerse - Gesture Recognition System");
        stage.setScene(scene);
        stage.show();

        connectESP32Async();
    }

    private void connectESP32Async() {
        dbExecutor.submit(() -> {
            if (!esp32Client.isConnected()) {
                try {
                    esp32Client.connect();
                    updateESPStatus("Connected");
                } catch (Exception ex) {
                    updateESPStatus("Disconnected");
                    System.out.println("ESP32 unavailable: " + ex.getMessage());
                }
            }
        });
    }

    private void startSystem() {
        if (running) {
            return;
        }

        try {
            camera.startCamera();
            running = true;
            processor.reset();
            updateCameraStatus("Started");
        } catch (Exception ex) {
            updateCameraStatus("Failed to Start");
            System.out.println(ex.getMessage());
            return;
        }

        inferenceExecutor.submit(() -> {
            if (!modelsLoaded) {
                try {
                    recognizer.loadModel();
                    modelsLoaded = true;
                } catch (Exception ex) {
                    System.out.println("Model load failed: " + ex.getMessage());
                    updateGesture("Model Error", 0.0f);
                }
            }
        });

        dbExecutor.submit(() -> {
            if (!dbConnected) {
                try {
                    databaseManager.connect();
                    dbConnected = true;
                    updateDbStatus("Connected");
                } catch (Exception ex) {
                    dbConnected = false;
                    updateDbStatus("Unavailable");
                    System.out.println("Database unavailable: " + ex.getMessage());
                }
            }
        });

        cameraTimer = new AnimationTimer() {
            @Override
            public void handle(long now) {
                if (!running) {
                    return;
                }

                Mat frame = camera.captureFrame();
                if (frame == null) {
                    return;
                }

                try {
                    MatOfByte buffer = new MatOfByte();
                    try {
                        Imgcodecs.imencode(".jpg", frame, buffer);
                        Image image = new Image(
                                new ByteArrayInputStream(buffer.toArray()));
                        cameraView.setImage(image);
                    } finally {
                        buffer.release();
                    }

                    if (modelsLoaded && inferenceBusy.compareAndSet(false, true)) {
                        Mat inferenceFrame = frame.clone();
                        inferenceExecutor.submit(() -> processFrame(inferenceFrame));
                    }
                } finally {
                    frame.release();
                }
            }
        };

        cameraTimer.start();
    }

    private void processFrame(Mat frame) {
        try {
            if (!running) {
                return;
            }

            GestureRecognizer.RecognitionResult result =
                    recognizer.recognize(frame);

            GestureType rawGesture = result.gesture();
            float confidence = result.confidence();

            if (result.landmarks() == null) {
                updateGesture("No hand detected", 0.0f);
            } else if (rawGesture == GestureType.UNKNOWN) {
                updateGesture("Unknown", confidence);
            } else {
                updateGesture(rawGesture.getDisplayName(), confidence);
            }

            GestureEvent stableEvent =
                    processor.process(rawGesture, confidence);

            if (stableEvent != null) {
                LEDPattern pattern = mapGestureToLEDPattern(stableEvent.getGesture());
                dbExecutor.submit(() -> {
                    if (esp32Client.isConnected()) {
                        try {
                            esp32Client.setLEDPattern(pattern);
                        } catch (Exception ex) {
                            updateESPStatus("Disconnected");
                            System.out.println("ESP32 update failed: " + ex.getMessage());
                        }
                    }

                    if (dbConnected) {
                        try {
                            databaseManager.saveGesture(stableEvent);
                        } catch (Exception ex) {
                            System.out.println("Unable to save gesture: " + ex.getMessage());
                        }
                    }
                });
            }
        } catch (Exception ex) {
            System.out.println("Inference error: " + ex.getMessage());
        } finally {
            frame.release();
            inferenceBusy.set(false);
        }
    }

    private static LEDPattern mapGestureToLEDPattern(GestureType gesture) {
        return switch (gesture) {
            case OPEN_PALM -> new LEDPattern(15);
            case THUMBS_DOWN -> new LEDPattern(0);
            case ONE_FINGER -> new LEDPattern(8);
            case TWO_FINGERS -> new LEDPattern(12);
            case THREE_FINGERS -> new LEDPattern(14);
            case THUMBS_UP -> new LEDPattern(5);
            case UNKNOWN -> new LEDPattern(0);
        };
    }

    private void stopCameraFeed() {
        running = false;

        if (cameraTimer != null) {
            cameraTimer.stop();
            cameraTimer = null;
        }

        camera.stopCamera();
        processor.reset();
        cameraView.setImage(null);
        updateCameraStatus("Stopped");
        updateGesture("Waiting...", 0.0f);

        dbExecutor.submit(() -> {
            if (esp32Client.isConnected()) {
                try {
                    esp32Client.turnOffAll();
                } catch (Exception ex) {
                    System.out.println("Unable to turn off LEDs: " + ex.getMessage());
                }
            }
        });
    }

    public void updateGesture(String gesture, float confidence) {
        Platform.runLater(() -> {
            gestureLabel.setText("Gesture: " + gesture);
            confidenceLabel.setText(
                    String.format("Confidence: %.2f%%", confidence * 100));
        });
    }

    public void updateCameraStatus(String status) {
        Platform.runLater(() ->
                cameraStatus.setText("Camera: " + status));
    }

    public void updateESPStatus(String status) {
        Platform.runLater(() ->
                espStatus.setText("ESP32: " + status));
    }

    private void updateDbStatus(String status) {
        Platform.runLater(() ->
                dbStatus.setText("Database: " + status));
    }

    @Override
    public void stop() {
        running = false;

        if (cameraTimer != null) {
            cameraTimer.stop();
        }

        camera.stopCamera();
        inferenceExecutor.shutdownNow();
        dbExecutor.shutdownNow();

        try {
            recognizer.close();
        } catch (Exception ex) {
            System.out.println("Error closing recognizer: " + ex.getMessage());
        }

        try {
            esp32Client.disconnect();
        } catch (Exception ex) {
            System.out.println("Error disconnecting ESP32: " + ex.getMessage());
        }

        databaseManager.disconnect();
    }
}
