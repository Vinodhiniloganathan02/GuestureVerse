
package device;

public class LEDPattern {

    private final int pattern;

    public LEDPattern(int pattern) {
        if (pattern < 0 || pattern > 15) {
            throw new IllegalArgumentException(
                "LED pattern must be between 0 and 15"
            );
        }
        this.pattern = pattern;
    }

    public int getPattern() {
        return pattern;
    }

    public boolean isLedOn(int ledNumber) {
        if (ledNumber < 1 || ledNumber > 4) {
            throw new IllegalArgumentException(
                "LED number must be between 1 and 4"
            );
        }

        return (pattern & (1 << (4 - ledNumber))) != 0;
    }

    public String toBinaryString() {
        return String.format("%4s",
                Integer.toBinaryString(pattern)).replace(' ', '0');
    }
}
