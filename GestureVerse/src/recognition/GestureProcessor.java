 
package recognition;

import app.AppConfig;

public class GestureProcessor {

    private GestureType candidateGesture = GestureType.UNKNOWN;
    private GestureType lastEmittedGesture = GestureType.UNKNOWN;
    private int stableCount = 0;
    private int invalidCount = 0;

    public GestureEvent process(
            GestureType gesture, float confidence) {

        if (gesture == null
                || gesture == GestureType.UNKNOWN
                || confidence < AppConfig.CONFIDENCE_THRESHOLD) {
            candidateGesture = GestureType.UNKNOWN;
            stableCount = 0;
            if (invalidCount < AppConfig.STABLE_FRAMES) {
                invalidCount++;
            }
            if (invalidCount >= AppConfig.STABLE_FRAMES) {
                lastEmittedGesture = GestureType.UNKNOWN;
            }
            return null;
        }

        invalidCount = 0;

        if (gesture == candidateGesture) {
            if (stableCount < AppConfig.STABLE_FRAMES) {
                stableCount++;
            }
        } else {
            candidateGesture = gesture;
            stableCount = 1;
        }

        if (stableCount >= AppConfig.STABLE_FRAMES
                && candidateGesture != lastEmittedGesture) {
            lastEmittedGesture = candidateGesture;
            return new GestureEvent(candidateGesture, confidence);
        }

        return null;
    }

    public void reset() {
        candidateGesture = GestureType.UNKNOWN;
        lastEmittedGesture = GestureType.UNKNOWN;
        stableCount = 0;
        invalidCount = 0;
    }
}
