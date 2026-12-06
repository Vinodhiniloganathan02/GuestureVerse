 
package recognition;

import java.time.LocalDateTime;

public class GestureEvent {

    private final GestureType gesture;
    private final float confidence;
    private final LocalDateTime timestamp;

    public GestureEvent(GestureType gesture, float confidence) {
        this.gesture = gesture;
        this.confidence = confidence;
        this.timestamp = LocalDateTime.now();
    }

    public GestureType getGesture() {
        return gesture;
    }

    public float getConfidence() {
        return confidence;
    }

    public LocalDateTime getTimestamp() {
        return timestamp;
    }
}
