
package device;

import app.AppConfig;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

public class ESP32Client implements LEDController {

    private final HttpClient client;
    private boolean connected = false;

    public ESP32Client() {
        client = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(5))
                .build();
    }

    @Override
    public void connect() {
        try {
            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(AppConfig.ESP32_URL + "/status"))
                    .timeout(Duration.ofSeconds(5))
                    .GET()
                    .build();

            HttpResponse<String> response = client.send(
                    request, HttpResponse.BodyHandlers.ofString());

            connected = response.statusCode() == 200;

            if (!connected) {
                throw new RuntimeException("ESP32 connection failed");
            }

            System.out.println("ESP32 Connected Successfully");

        } catch (Exception e) {
            connected = false;
            throw new RuntimeException("Unable to connect to ESP32", e);
        }
    }

    @Override
    public void setLEDPattern(LEDPattern pattern) {
        if (!connected) {
            throw new IllegalStateException("ESP32 is not connected");
        }

        try {
            String url = AppConfig.ESP32_URL
                    + "/led?pattern=" + pattern.getPattern();

            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(url))
                    .timeout(Duration.ofSeconds(5))
                    .GET()
                    .build();

            client.send(request, HttpResponse.BodyHandlers.ofString());

        } catch (Exception e) {
            throw new RuntimeException("Unable to update LEDs", e);
        }
    }

    @Override
    public void turnOffAll() {
        setLEDPattern(new LEDPattern(0));
    }

    @Override
    public void disconnect() {
        if (connected) {
            turnOffAll();
            connected = false;
        }
    }

    @Override
    public boolean isConnected() {
        return connected;
    }
}
