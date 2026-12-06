
package device;

public interface LEDController {

    void connect();

    void setLEDPattern(LEDPattern pattern);

    void turnOffAll();

    void disconnect();

    boolean isConnected();
}
