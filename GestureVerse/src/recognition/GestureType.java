 
package recognition;

public enum GestureType {

    OPEN_PALM("Open Palm"),
    THUMBS_DOWN("Thumbs Down"),
    ONE_FINGER("One Finger"),
    TWO_FINGERS("Two Fingers"),
    THREE_FINGERS("Three Fingers"),
    THUMBS_UP("Thumbs Up"),
    UNKNOWN("Unknown");

    private final String displayName;

    GestureType(String displayName) {
        this.displayName = displayName;
    }

    public String getDisplayName() {
        return displayName;
    }

    public static GestureType fromLabel(String label) {
        if (label == null) {
            return UNKNOWN;
        }

        String formatted = label.trim()
                .toUpperCase()
                .replace(" ", "_")
                .replace("-", "_");

        try {
            return GestureType.valueOf(formatted);
        } catch (IllegalArgumentException e) {
            return UNKNOWN;
        }
    }
}
