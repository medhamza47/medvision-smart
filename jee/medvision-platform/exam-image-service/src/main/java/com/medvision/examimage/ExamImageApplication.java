package com.medvision.examimage;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.scheduling.annotation.EnableScheduling;

@SpringBootApplication(scanBasePackages = "com.medvision")
@EnableScheduling
public class ExamImageApplication {
    public static void main(String[] args) {
        SpringApplication.run(ExamImageApplication.class, args);
    }
}
