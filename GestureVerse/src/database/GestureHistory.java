 
package database;

import java.time.LocalDateTime;

public class GestureHistory {

    private int id;
    private String gesture;
    private float confidence;
    private LocalDateTime detectedAt;

    public GestureHistory(int id, String gesture,
                          float confidence,
                          LocalDateTime detectedAt) {
        this.id = id;
        this.gesture = gesture;
        this.confidence = confidence;
        this.detectedAt = detectedAt;
    }

    public int getId() {
        return id;
    }

    public String getGesture() {
        return gesture;
    }

    public float getConfidence() {
        return confidence;
    }

    public LocalDateTime getDetectedAt() {
        return detectedAt;
    }
}
