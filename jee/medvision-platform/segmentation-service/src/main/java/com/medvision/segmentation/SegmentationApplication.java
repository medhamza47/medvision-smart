package com.medvision.segmentation;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.cloud.openfeign.EnableFeignClients;
import org.springframework.scheduling.annotation.EnableScheduling;

@SpringBootApplication(scanBasePackages = "com.medvision")
@EnableFeignClients
@EnableScheduling
public class SegmentationApplication {
    public static void main(String[] args) {
        SpringApplication.run(SegmentationApplication.class, args);
    }
}
