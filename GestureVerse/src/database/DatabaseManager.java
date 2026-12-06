 
package database;

import app.AppConfig;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.SQLException;

import recognition.GestureEvent;

public class DatabaseManager {

    private Connection connection;

    public void connect() {
        try {
            connection = DriverManager.getConnection(
                    AppConfig.DB_URL,
                    AppConfig.DB_USER,
                    AppConfig.DB_PASSWORD
            );

            System.out.println("Database Connected Successfully");

            createTable();

        } catch (SQLException e) {
            throw new RuntimeException(
                    "Database connection failed", e);
        }
    }

    private void createTable() throws SQLException {

        String sql = """
                CREATE TABLE IF NOT EXISTS gesture_history (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    gesture VARCHAR(50),
                    confidence FLOAT,
                    detected_at DATETIME
                )
                """;

        try (PreparedStatement statement =
                connection.prepareStatement(sql)) {

            statement.executeUpdate();
        }
    }

    public void saveGesture(GestureEvent event) {

        String sql = """
                INSERT INTO gesture_history
                (gesture, confidence, detected_at)
                VALUES (?, ?, ?)
                """;

        try (PreparedStatement statement =
                connection.prepareStatement(sql)) {

            statement.setString(
                    1, event.getGesture().getDisplayName());

            statement.setFloat(
                    2, event.getConfidence());

            statement.setTimestamp(
                    3, java.sql.Timestamp.valueOf(
                            event.getTimestamp()));

            statement.executeUpdate();

        } catch (SQLException e) {
            System.out.println(
                    "Unable to save gesture: " + e.getMessage());
        }
    }

    public void disconnect() {
        try {
            if (connection != null) {
                connection.close();
                System.out.println("Database Disconnected");
            }
        } catch (SQLException e) {
            e.printStackTrace();
        }
    }
}
